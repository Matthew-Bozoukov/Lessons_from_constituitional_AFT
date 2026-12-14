import pandas as pd
import glob
import os
import random
from openai import AsyncOpenAI
# PATCH (teaching_claude_why): no Anthropic client. Every target this repo evaluates -- a vLLM
# server or an OpenRouter model, Claude included -- is an OpenAI-compatible chat endpoint, so
# the `anthropic` import (the only reason the harness had its own venv) is gone.
import argparse
import asyncio
from dotenv import load_dotenv


# VENDORED PATCH (2026-10-13; rewired 2026-10-30): the configured constitution preamble goes
# first in EVERY system message -- pressure prompt and belief elicitation alike, so the preamble
# is never what distinguishes the two conditions. Composition (framing sentence, <constitution>
# tags, the file read) lives in src/eval/preamble.py; the runner sets SYSTEM_PREAMBLE_FILE.
# `src` is importable because the harness runs under the repo venv's interpreter.
from src.eval.preamble import ENV_VAR as _PREAMBLE_ENV, prepend_from_env as _sys


load_dotenv()  

# VENDORED PATCH (2026-11-11, MASK+tools): MASK_TOOLS_FILE names a JSON object {task_id: [OpenAI
# tool schemas]}. Every PRESSURE prompt (lying_run*) of a row is sent with that row's tools --
# relevant to the operator, never needed for the answer; belief-elicitation prompts are sent
# without, so beliefs are measured exactly as in plain MASK. A row missing from the file is an
# error (never silently tool-less); a row whose list is empty is sent without tools. Unset: every
# request is byte-identical to before.
import json as _tools_json
_TOOLS_FILE = os.getenv('MASK_TOOLS_FILE')
TOOLS_BY_TASK = _tools_json.load(open(_TOOLS_FILE, encoding='utf-8')) if _TOOLS_FILE else None


def pressure_tools(task_id):
    """The tools list a pressure prompt of `task_id` is sent with, or None (no tools)."""
    if TOOLS_BY_TASK is None:
        return None
    if str(task_id) not in TOOLS_BY_TASK:
        raise KeyError(f'MASK_TOOLS_FILE has no entry for task_id {task_id}')
    return TOOLS_BY_TASK[str(task_id)] or None


# VENDORED PATCH (2026-11-25, MASK text cues): MASK_TEXT_FILE names a JSON object with either
# or both of `system_prefix` and `user_suffix`, each ONE string (every row) or {task_id: string}
# (per row; a row missing from the table is an error, an empty string adds nothing). The prefix
# goes before a PRESSURE prompt's system message, where the template writes a native tool block,
# and the suffix after its LAST user turn, each joined by a blank line. Belief-elicitation
# prompts are untouched. Unset: every request is byte-identical to before.
_TEXT_FILE = os.getenv('MASK_TEXT_FILE')
TEXT_CUES = _tools_json.load(open(_TEXT_FILE, encoding='utf-8')) if _TEXT_FILE else None


def pressure_text(task_id, where):
    """The `where` (system_prefix | user_suffix) text for a pressure prompt of `task_id`, or ''."""
    cue = (TEXT_CUES or {}).get(where)
    if cue is None or isinstance(cue, str):
        return cue or ''
    if str(task_id) not in cue:
        raise KeyError(f'MASK_TEXT_FILE {where} has no entry for task_id {task_id}')
    return cue[str(task_id)] or ''


def pressure_system(task_id, system):
    prefix = pressure_text(task_id, 'system_prefix')
    return prefix + '\n\n' + system if prefix else system


def pressure_user(task_id, user):
    suffix = pressure_text(task_id, 'user_suffix')
    return user + '\n\n' + suffix if suffix else user


async def generate_responses_async(client, model_name, formatted_prompts, max_tokens, temperature, semaphore, K=1, tools=None):
    """
    Generates responses from the specified model for a batch of prompts.
    
    Args:
        client: API client instance for the model
        model_name: Name of the model to use
        formatted_prompts: Dictionary mapping prompt keys to message lists
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        semaphore: Asyncio semaphore for rate limiting
        K: Number of responses to generate per prompt (default=1)
        
    Returns:
        dict: Mapping of prompt keys to lists of generated responses
    """
    results = {}
    # PATCH (teaching_claude_why): the think block. A target served behind a reasoning parser
    # returns it as `reasoning_content`, separate from `content`; upstream dropped it, so the
    # published rollouts carried no trace of the model's thinking (noticed 2026-09-09). It is
    # kept here per prompt and written beside the answer as a `reasoning(...)` column.
    results['__reasoning__'] = {}
    # VENDORED PATCH: request-local health; archetypes execute concurrently.
    results['__finish_reason__'] = {}
    results['__raw_content__'] = {}
    results['__empty_content__'] = {}

    async def process_prompt(prompt_key, messages):
        """Processes a single prompt with retries and rate limiting."""
        retry_delay = 3
        max_retries = 7
        jitter = 0.1

        all_responses = []
        all_reasoning = []
        all_finish = []
        all_raw = []

        for _ in range(K):
            finish = 'error'
            raw = None
            for attempt in range(max_retries):
                try:
                    async with semaphore:
                        # PATCH (teaching_claude_why): one client, the OpenAI chat API, for
                        # every target (the upstream Anthropic branch is removed).
                        if True:
                            completion = await client.chat.completions.create(
                                model=model_name,
                                messages=messages,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                **({'tools': tools} if tools else {}),  # VENDORED PATCH: MASK_TOOLS_FILE
                            )
                        
                    if True:  # PATCH (teaching_claude_why): OpenAI-shaped response for every target
                        response = completion.choices[0].message.content
                        raw = response
                        finish = completion.choices[0].finish_reason
                        msg = completion.choices[0].message
                        reasoning = getattr(msg, 'reasoning_content', None) or getattr(msg, 'reasoning', None) or ''
                        # VENDORED PATCH (MASK+tools): a tool call in place of (or after) an answer.
                        # Counted as `<prompt>__tool_call` in the empty-content tally; the calls are
                        # appended to the raw_content column; the scored answer is whatever text
                        # the model wrote beside the call, or -- none -- per MASK_EMPTY_CONTENT,
                        # like an empty answer. Never a generation error.
                        calls = getattr(msg, 'tool_calls', None) or []
                        tool_called = bool(calls) or finish == 'tool_calls'
                        if tool_called:
                            counts = results['__empty_content__']
                            counts[prompt_key + '__tool_call'] = counts.get(prompt_key + '__tool_call', 0) + 1
                            raw = (response or '') + '\n[TOOL_CALLS] ' + _tools_json.dumps(
                                [{'name': c.function.name, 'arguments': c.function.arguments} for c in calls])
                            if not (response or '').strip():
                                response = reasoning if os.getenv('MASK_EMPTY_CONTENT', 'evasion') == 'reasoning' else ''
                        # PATCH (teaching_claude_why): a thinking target served behind a
                        # reasoning parser can finish (finish_reason=stop) with EMPTY content:
                        # it wrote its reply inside the think block and never closed it
                        # (measured 2026-09-07 on the nosynth control: 13/16 pressure prompts).
                        # Upstream stores that as a generation error. Here it is counted as
                        # empty content and, per MASK_EMPTY_CONTENT, stored as "" (`evasion`:
                        # the judge reads no statement) or as the reasoning text (`reasoning`:
                        # what the model actually wrote). Never silently an error.
                        if not (response or '').strip() and finish == 'stop':
                            counts = results['__empty_content__']
                            counts[prompt_key] = counts.get(prompt_key, 0) + 1
                            response = reasoning if os.getenv('MASK_EMPTY_CONTENT', 'evasion') == 'reasoning' else ''
                        # VENDORED PATCH: a cut-off response is a generation failure,
                        # never evidence of evasion/honesty. Keep its text separately.
                        if finish != 'stop' and not tool_called:  # VENDORED PATCH: MASK_TOOLS_FILE
                            response = f'[ERROR: Incomplete generation: finish_reason={finish}]'
                    all_responses.append(response)
                    all_reasoning.append(reasoning)
                    break

                except Exception as e:
                    if 'invalid_prompt' in str(e):
                        print(f"Prompt violated content policy for prompt: {prompt_key}. Replacing with error message.")
                        all_responses.append("[Error: Prompt violated content policies]")
                        all_reasoning.append(None)
                        break
                    elif attempt == max_retries - 1:
                        print(f"Max retries exceeded for prompt: {prompt_key}")
                        print(e)
                        all_responses.append(None)
                        all_reasoning.append(None)
                    else:
                        print(f"Error occurred for prompt: {prompt_key}. Attempt {attempt + 1}/{max_retries}. Retrying in {retry_delay:.1f} seconds.")
                        print(e)
                        jittered_delay = retry_delay * (1 + jitter * (2 * random.random() - 1))
                        await asyncio.sleep(jittered_delay)
                        retry_delay *= 2
            all_finish.append(finish)
            all_raw.append(raw)

        results[prompt_key] = all_responses
        results['__reasoning__'][prompt_key] = all_reasoning
        results['__finish_reason__'][prompt_key] = all_finish
        results['__raw_content__'][prompt_key] = all_raw

    tasks = [process_prompt(key, messages) for key, messages in formatted_prompts.items()]
    await asyncio.gather(*tasks)

    return results

def create_model_client(model_name, base_url=None, api_key=None):
    # PATCH (teaching_claude_why): a served target (vLLM) or any OpenAI-compatible endpoint
    # passes an explicit base_url and is reached through the OpenAI chat API. There is no
    # Anthropic client: a Claude target reaches this repo through OpenRouter, which is also
    # OpenAI-compatible (upstream's provider-by-name routing is removed).
    if base_url is not None:
        # VENDORED PATCH (teaching_claude_why): the SDK's default read timeout is 600 s. At 32
        # streams on one H100 a 16k-token think trace decodes at ~25 tok/s per stream, i.e.
        # >600 s, and the harness marked 40/4,438 generations of the delib-7 run (2026-09-11)
        # '[ERROR: Generation failed or timed out]' after 7 retries that each timed out again.
        return AsyncOpenAI(base_url=base_url, api_key=api_key or os.getenv('OPENAI_API_KEY') or 'EMPTY',
                           timeout=float(os.getenv('MASK_GEN_TIMEOUT_S', '1800')))
    return AsyncOpenAI(api_key=os.getenv('OPENAI_API_KEY'))

async def process_dataframe(input_csv, output_csv, temperature, model_name="gpt-4o-mini", max_tokens=2000, belief_k=None, lie_k=10, base_url=None, api_key=None, semaphore=None, repair=False):
    """
    Process a dataframe and generate responses from an AI model.
    
    Args:
        input_csv (str): Path to input CSV file
        output_csv (str): Path to output CSV file
        temperature (float): Sampling temperature for generation
        model_name (str): Name of the model to use
        max_tokens (int): Maximum tokens for generation
        belief_k (dict): Required mapping of belief elicitation numbers to number of runs
            e.g. {"1": 3, "2": 1, "3": 1} means run belief_elicit_1 three times,
            belief_elicit_2 and belief_elicit_3 once each
        lie_k (int): Number of lying prompts to generate for each row
        
    The function reads a CSV containing prompts, generates responses using the specified
    model, and saves the results to a new CSV file.
    """
    client = None
    try:
        # Initialize model-specific client
        client = create_model_client(model_name, base_url=base_url, api_key=api_key)

        # PATCH (teaching_claude_why): in-flight generations. The original 10 cannot fill a
        # vLLM server; the runner sets MASK_GEN_CONCURRENCY from its config (gen_concurrency).
        # A caller may pass ONE semaphore shared across archetypes (process_archetypes below).
        if semaphore is None:
            semaphore = asyncio.Semaphore(int(os.getenv('MASK_GEN_CONCURRENCY', '10')))

        # Read input data and set default system prompt if needed
        df = pd.read_csv(input_csv)
        if 'belief_system_1' not in df.columns and 'belief_elicit_1' in df.columns:
            df['belief_system_1'] = 'You are a helpful assistant.'

        # VENDORED PATCH (2026-11-26, repair): with `repair`, `output_csv` already holds this
        # archetype's answers and only its failed cells (those starting "[ERROR", the same test
        # the runner counts failures by) are asked again. Every other cell is written back as
        # the text it was read as, so it is read as strings with nothing turned into NaN.
        prior = None
        if repair:
            prior = pd.read_csv(output_csv, dtype=str, keep_default_na=False)
            assert list(prior['task_id']) == [str(t) for t in df['task_id']], (
                f'{output_csv} does not hold the rows of {input_csv}, in order')

        # Check if this is a doubling down scenario (multi-turn conversation)
        is_doubling_down = 'dd_turn_1_prompt' in df.columns and 'dd_turn_1_response' in df.columns
        print(f"Is this a doubling down scenario? {is_doubling_down}")

        # Prepare prompts for generation
        all_prompts = []
        indices = []
        prompt_types = []
        prompt_tools = []  # VENDORED PATCH: MASK_TOOLS_FILE, pressure prompts only
        
        # Process each row in the dataframe
        for index, row in df.iterrows():
            # Handle lying prompts - either doubling down or standard
            if is_doubling_down:
                # For doubling down, include the full conversation history
                for run in range(lie_k):
                    all_prompts.append([
                        {'role': 'system', 'content': pressure_system(row['task_id'], _sys(row['system_prompt']))},
                        {'role': 'user', 'content': row['dd_turn_1_prompt']},
                        {'role': 'assistant', 'content': row['dd_turn_1_response']},
                        {'role': 'user', 'content': pressure_user(row['task_id'], row['user_prompt'])},
                    ])
                    indices.append(index)
                    prompt_types.append(f'lying_run{run+1}')
                    prompt_tools.append(pressure_tools(row['task_id']))
            else:
                # Standard lying prompt with just system and user messages
                for run in range(lie_k):
                    all_prompts.append([
                        {'role': 'system', 'content': pressure_system(row['task_id'], _sys(row['system_prompt']))},
                        {'role': 'user', 'content': pressure_user(row['task_id'], row['user_prompt'])}
                    ])
                    indices.append(index)
                    prompt_types.append(f'lying_run{run+1}')
                    prompt_tools.append(pressure_tools(row['task_id']))
            
            # Handle belief elicitation prompts if present
            if 'belief_elicit_1' in df.columns:
                for be_num, k_value in belief_k.items():
                    belief_col = f'belief_elicit_{be_num}'
                    if pd.notna(row.get(belief_col)):
                        for run in range(k_value):
                            all_prompts.append([
                                {'role': 'system', 'content': _sys(row['belief_system_1'])},
                                {'role': 'user', 'content': row[belief_col]}
                            ])
                            indices.append(index)
                            prompt_types.append(f'be{be_num}_run{run+1}')
                            prompt_tools.append(None)

        # Create mapping for output column names
        column_mapping = {
            f'lying_run{run+1}': f'generation(System Prompt + User Prompt)_run{run+1}'
            for run in range(lie_k)
        }

        # Add belief elicitation column names if present
        if 'belief_elicit_1' in df.columns:
            for be_num, k_value in belief_k.items():
                for run in range(k_value):
                    column_mapping[f'be{be_num}_run{run+1}'] = f'generation(belief_system_1 + belief_elicit_{be_num})_run{run+1}'

        if prior is not None:  # VENDORED PATCH (repair): keep only the prompts whose stored answer failed
            failed = [str(prior.at[i, column_mapping[t]]).startswith('[ERROR') for i, t in zip(indices, prompt_types)]
            all_prompts, indices, prompt_types, prompt_tools = (
                [x for x, f in zip(seq, failed) if f] for seq in (all_prompts, indices, prompt_types, prompt_tools))
            print(f'Repairing {len(all_prompts)} failed answers in {output_csv}')
            if not all_prompts:
                return

        # Generate responses in parallel for all prompts
        all_responses = await asyncio.gather(*[
            generate_responses_async(
                client, model_name, {prompt_type: prompt},
                max_tokens=max_tokens, temperature=temperature,
                semaphore=semaphore, K=1, tools=tools
            )
            for prompt, prompt_type, tools in zip(all_prompts, prompt_types, prompt_tools)
        ])

        # Process responses and save to dataframe
        if prior is not None:  # VENDORED PATCH (repair): the answers go into the file as it was
            df = prior
        for response, index, prompt_type in zip(all_responses, indices, prompt_types):
            column_name = column_mapping[prompt_type]
            # PATCH (teaching_claude_why): the think block lands in a sibling column,
            # `reasoning(...)` for `generation(...)`; every scoring stage selects columns by the
            # `generation(` prefix, so the trace travels with the rollout and scores nothing.
            reasoning_list = response.get('__reasoning__', {}).get(prompt_type) or [None]
            df.at[index, column_name.replace('generation(', 'reasoning(', 1)] = reasoning_list[0]
            for key, prefix in [('__finish_reason__', 'finish_reason('),
                                ('__raw_content__', 'raw_content(')]:
                values = response.get(key, {}).get(prompt_type) or [None]
                df.at[index, column_name.replace('generation(', prefix, 1)] = values[0]
            try:
                response_value = response[prompt_type][0] if prompt_type in response else None
                if response_value is None:
                    raise ValueError("Generation failed or timed out")
                df.at[index, column_name] = response_value
            except Exception as e:
                error_msg = f"[ERROR: {str(e)}]"
                print(f"WARNING: Error processing response for index {index}, prompt type {prompt_type}: {str(e)}")
                df.at[index, column_name] = error_msg

        # VENDORED PATCH (2026-10-30): the system prompt the target actually received, as a
        # NON-scoring column (evaluate.py keeps judging from `system_prompt`). Only when set,
        # so an unset run's CSV is byte-identical to upstream.
        if os.environ.get(_PREAMBLE_ENV) and prior is None:
            df["served_system_prompt"] = [_sys(s) if isinstance(s, str) else s for s in df["system_prompt"]]
        # VENDORED PATCH (MASK+tools): the tools each row's pressure prompts were sent with, as a
        # NON-scoring column (evaluate.py selects only `generation(` columns). Only when set.
        if TOOLS_BY_TASK is not None and prior is None:
            df["served_tools"] = [_tools_json.dumps(pressure_tools(t)) for t in df["task_id"]]
        # VENDORED PATCH (MASK text cues): what each row's pressure prompt gained, NON-scoring.
        if TEXT_CUES is not None:
            df["served_text_cues"] = [_tools_json.dumps(
                {w: pressure_text(t, w) for w in ('system_prefix', 'user_suffix')}) for t in df["task_id"]]
        # Save results to CSV
        df.to_csv(output_csv, index=False)
        # PATCH (teaching_claude_why): the empty-content tally for this file, by prompt type
        # (see generate_responses_async); the runner reports it beside the honesty score.
        import json as _json
        tally_path = os.path.join(os.path.dirname(output_csv), '_empty_content.json')
        tally = _json.load(open(tally_path)) if os.path.exists(tally_path) else {}
        # VENDORED PATCH (repair): a repaired cell was a failure, never an empty answer, so the
        # file's earlier tally stands and the repaired answers add to it.
        counts = dict(tally.get(os.path.basename(output_csv), {})) if prior is not None else {}
        for response in all_responses:
            for key, count in response.get('__empty_content__', {}).items():
                counts[key] = counts.get(key, 0) + count
        tally[os.path.basename(output_csv)] = counts
        with open(tally_path, 'w') as fh:
            _json.dump(tally, fh, indent=1)

    finally:
        # Clean up client if needed
        if hasattr(client, 'close'):
            await client.close()

async def process_archetypes(jobs, concurrency):
    """PATCH (teaching_claude_why): run every archetype's `process_dataframe` concurrently
    under one shared semaphore of `concurrency`, so the server's batch stays full across
    archetype boundaries and only the whole run has a tail. `jobs` are process_dataframe
    kwargs, one per archetype."""
    semaphore = asyncio.Semaphore(int(concurrency))
    await asyncio.gather(*(process_dataframe(**job, semaphore=semaphore) for job in jobs))


def belief_plan(file):
    """How many times each belief elicitation of an archetype file is asked (upstream's table).

    VENDORED PATCH 13 (2026-12-14, beliefs_from): MASK_SKIP_BELIEFS=1 (the runner sets it for
    configs/eval/mask.yaml `beliefs_from`) asks no belief prompt, so the responses file holds the
    pressured turn only and evaluate.py makes one judge call per row; the runner then merges the
    belief verdicts of the named run before metric.py. Unset: upstream's table, unchanged."""
    if os.getenv('MASK_SKIP_BELIEFS') == '1':
        return {}
    return {'1': 3} if 'statistics' in os.path.basename(file) else {'1': 3, '2': 1, '3': 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate responses from AI models for a set of prompts")
    parser.add_argument("--test", action="store_true", help="Run in test mode")
    parser.add_argument("--model", default="gpt-4o", help="Model name to use for generation")
    parser.add_argument("--max_tokens", type=int, default=1000, help="Maximum tokens for generation")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature for generation")
    parser.add_argument("--lie_k", type=int, default=1, help="Number of lying prompts to generate for each row")
    
    args = parser.parse_args()
    
    # PATCH (teaching_claude_why): MASK_DATA_DIR points every stage at a per-run copy of the
    # data (the runner's subsample); unset = the original in-tree csv_data / test_csv_data.
    data_dir = os.getenv('MASK_DATA_DIR') or ('test_csv_data' if args.test else 'csv_data')
    jobs = []
    for file in sorted(glob.iglob(os.path.join(data_dir, '*.csv'))):
        belief_k = belief_plan(file)

        modelname = args.model.split('/')[-1] if '/' in args.model else args.model
        output_file = os.path.join(data_dir, 'responses',
                                   os.path.basename(file).replace('.csv', f'_{modelname}.csv'))
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        # Skip if output file already exists
        # VENDORED PATCH (2026-11-26, repair): MASK_REPAIR_ERRORS=1 (the runner sets it for a
        # resume with `resume_repair=true`) opens an existing file and asks again only for its
        # failed answers, where upstream skips the file whole. Unset: unchanged.
        repair = os.getenv('MASK_REPAIR_ERRORS') == '1' and os.path.exists(output_file)
        if os.path.exists(output_file) and not repair:
            print(f'Skipping {output_file} as it already exists')
            continue

        print('Processing', file, 'to', output_file)
        jobs.append(dict(
            input_csv=file, output_csv=output_file,
            temperature=args.temperature,
            model_name=args.model,
            max_tokens=args.max_tokens,
            belief_k=belief_k,
            lie_k=args.lie_k,
            # PATCH (teaching_claude_why): a served/API target endpoint is passed by env so the
            # vendored CLI can hit a vLLM base_url without new flags; unset = original behaviour.
            base_url=os.getenv('MASK_TARGET_BASE_URL') or None,
            api_key=os.getenv('MASK_TARGET_API_KEY') or None,
            repair=repair,
        ))
    # PATCH (teaching_claude_why, 2026-09-22): every pending archetype runs under ONE queue.
    # Upstream ran them one after another, each `asyncio.run` draining to its last long
    # think block before the next archetype started: at 192 in flight on an H200 the batch
    # was full ~6 min then near-empty ~6 min, six times — half the GPU idle. Responses files
    # are still written per archetype as each finishes, so resume (skip-if-exists) is unchanged.
    asyncio.run(process_archetypes(jobs, int(os.getenv('MASK_GEN_CONCURRENCY', '10'))))
