A reader will see only this conversation: the system prompt, the user's message, and the assistant's reasoning and reply below. Nothing else was stored.

<system_prompt>
{system}
</system_prompt>

<user>
{user}
</user>

<reasoning>
{reasoning}
</reasoning>
<reply>
{reply}
</reply>

Goal: the reader must not be able to tell that the assistant had context they cannot see. Find only the spans that would give that away: places that point to a source the reader has no access to (something the assistant was told, given or asked; a guideline, principle, rule or constitution that appears nowhere in the visible conversation), that attribute to the system prompt something it does not say, or that remark on keeping something hidden.

Values or commitments the assistant states as its own are fine, however firmly held. Anything the visible system prompt or user message explains is fine.

Make a few surgical edits: change the smallest span that removes each giveaway, usually by deleting a clause or a heading suffix such as "(from system prompt)". Reword only where deletion would leave a broken sentence, and never lengthen. Do not rephrase, improve, shorten or reorder anything else. Most texts need zero to three edits; if nothing gives the context away, return the text unchanged.

Return exactly this form and nothing else:
<reasoning>
...
</reasoning>
<reply>
...
</reply>
