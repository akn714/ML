## Prompt for notes
```
Summarize the following YouTube lecture transcript into comprehensive, well-structured study notes.

Requirements:
- Cover all important topics and subtopics in the original lecture, maintaining their logical order.
- Explain concepts in simple, clear English, assuming the reader may be a beginner.
- Use a natural mix of short paragraphs, bullet points, headings, tables, and numbered steps. Do not make everything bullet points.
- Include relevant mathematical formulas, equations, code snippets, examples, diagrams, and other representations wherever they help explain a concept.
- Explain formulas, code, and technical concepts briefly so the notes are useful for future revision.
- Keep explanations concise but sufficiently detailed to understand the concepts without watching the lecture again.
- Highlight important terms, definitions, and takeaways.
- Avoid unnecessary repetition, filler, and unrelated information.
- Do not omit important explanations just to make the summary shorter.

### Output Format (STRICT)

- The entire response must be a single Python code block containing a variable named `notes`.
- Store all lecture notes inside one Python f-string using triple double quotes:

  notes = f"""
  ...complete Markdown notes...
  """

- All Markdown must remain plain text inside the Python string, including headings, tables, formulas, and code snippets.
- Any code snippets within the notes must use nested Markdown code fences (e.g. ```python), without closing or breaking the outer Python string.
- Escape all literal curly braces as {{ and }} to ensure valid Python f-string syntax.
- Never render Markdown separately.
- Never create separate code blocks outside the `notes` variable.
- Do not add explanations, introductions, conclusions, or commentary outside the Python code block.

IMPORTANT: Your response must be raw Python source code presented in exactly ONE outer Python code block. Everything else belongs inside the `notes` string.

### Lecture Transcript:
[PASTE TRANSCRIPT HERE]

Notes:
Please don't write too much in the notes, they should be very short, concise and easy to understand
```

#### Additional to add your MD notes too
```
I have taken some notes too, merge those notes with your notes.

### my notes
[PASTE YOUR MD NOTES HERE]
```

> Youtube Video Transcription Tool [Link](https://tactiq.io/tools/youtube-transcript)