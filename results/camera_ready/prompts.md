# Query-only routing prompts

The placeholders mark where the original English query was inserted.

## Original language policy

```text
You route search queries over a collection of news videos. The videos are in English, Chinese, Korean, Russian and Arabic. The query can be issued in its original English or translated into one of those languages before searching; asking in the language the relevant videos speak usually works best.

Query: "{q}"

In which language should this query be issued? Reply with exactly one word: English, Chinese, Korean, Russian, or Arabic.
```

## Original restricted channel menu

```text
You route search queries over a collection of news videos in many languages. A video can be found through what is spoken in it (speech transcript), what is written on screen (on-screen text), or both combined.

Query: "{q}"

Which evidence is most likely to contain this query's answer? Reply with exactly one word: speech, screen_text, or both.
```

## Full channel menu

```text
You route search queries over a collection of news videos in many languages.
You can search the speech transcript, the text visible on screen, and visual frames.
When several channels are selected, the system combines their rankings.
Choose the most useful search for this query.

1. Speech
2. On-screen text
3. Visual frames
4. Speech and on-screen text
5. Speech and visual frames
6. On-screen text and visual frames
7. Speech, on-screen text and visual frames

Query: "{query}"

Reply with just the number of your choice.
```

## Language without hint

```text
You route search queries over a collection of news videos. The videos are in English, Chinese, Korean, Russian and Arabic. The query can be issued in its original English or translated into one of those languages before searching.

Query: "{query}"

In which language should this query be issued? Reply with exactly one word: English, Chinese, Korean, Russian, or Arabic.
```
