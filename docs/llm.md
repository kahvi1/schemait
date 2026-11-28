# LLM module

## What it sends

chat sends a POST request to http://localhost:11434/api/chat with this JSON body:
```json
{
    "model": "gemma4:26b",
    "messages": [
        {"role": "system", "content": "<the instructions>"},
        {"role": "user",   "content": "<the file_context text>"}
    ],
    "stream": false,
    "think": false,
    "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 2048}
}
```

The body has two messages:
- The system message holds the instructions. They're the same for every file, for example "write the meaning of this file in Indonesian".
- The user message holds what changes from file to file, which is your file_context text.

That's why chat takes two arguments. The other fields:

- stream: false: by default Ollama sends the answer in many small pieces, one per word, the way a chat window shows text appearing. false makes it send one complete answer, which is simpler to handle.
- think: false: Gemma can "think out loud" before it answers. In the POC this made the schema call run for 26 minutes without producing a card (pitfall 2 in CLAUDE.md), so it stays off.
- temperature: 0: Gemma picks the most likely next word every time instead of sampling. That makes repeated runs more alike. Not identical: CLAUDE.md §4 shows the duplicate's similarity changing between runs.
- num_ctx: 16384: how much text, counted in tokens, Gemma can read at once. A Provinsi sheet as CSV is about 3,000 tokens. If this number is too small, the input gets cut and Gemma never sees the bottom rows.
- num_predict: 2048: the maximum length of the answer, in tokens.

## What comes back

Ollama's reply is JSON like this. I've shortened it to the fields that matter:
```json
{
    "model": "gemma4:26b",
    "message": {"role": "assistant", "content": "Berkas ini berisi ..."},
    "done": true,
    "done_reason": "stop"
}
```

chat returns message.content, the answer text. Before returning it, it checks done_reason:
- "stop" means Gemma finished its answer.
- "length" means it hit num_predict and was cut off in the middle. Ollama doesn't treat that as an error, so your code has to: raise an exception. A cut-off card would otherwise cause a confusing failure later.




