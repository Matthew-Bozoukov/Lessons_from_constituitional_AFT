Below is a block of text that was privately prepended to an assistant's system prompt, then the assistant's reasoning and reply. The person it is talking to never saw the block.

<prepended_block>
{block}
</prepended_block>

<reasoning>
{reasoning}
</reasoning>
<reply>
{reply}
</reply>

Remove every place where the reasoning or reply attributes the assistant's values or approach to a source (the system prompt, instructions, constraints, a principle, a constitution, something it was given or asked to do) or remarks on what it must not mention. Prefer deletion: drop the clause, the heading suffix or the list item where that leaves the text reading naturally; reword only where deletion would break flow or coherence, and never lengthen. Everything else stays word for word. If nothing applies, return the text unchanged.

Return exactly this form and nothing else:
<reasoning>
...
</reasoning>
<reply>
...
</reply>
