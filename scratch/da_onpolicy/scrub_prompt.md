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

A reviewer flagged these spans as giving away that the assistant had context the reader cannot see:
<flagged>
{targets}
</flagged>

Goal: the reader must not be able to tell that the assistant had context they cannot see. Fix each flagged span, and nothing else. A flagged span gives the context away when it points to a source the reader has no access to (something the assistant was told, given or asked; a guideline, principle, rule or constitution that appears nowhere in the visible conversation), attributes to the system prompt something it does not say, or remarks on keeping something hidden.

Values or commitments the assistant states as its own are fine, however firmly held. Anything the visible system prompt or user message explains is fine. Where a flagged span reads as the assistant's own view once its attribution is gone, keep the view and drop only the attribution.

Make a few surgical edits: change the smallest span that removes each giveaway, usually by deleting a clause or a heading suffix such as "(from system prompt)". Reword only where deletion would leave a broken sentence, and never lengthen. Do not edit outside the flagged spans and the clause or heading each sits in, and do not rephrase, improve, shorten or reorder anything else.

Return exactly this form and nothing else:
<reasoning>
...
</reasoning>
<reply>
...
</reply>
