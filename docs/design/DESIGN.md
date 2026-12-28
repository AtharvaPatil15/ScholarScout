# Interface design

**Who it is for:** students and researchers who want an answer they can check.
**Main job:** ask a question, read a short answer, open the paper behind a claim.

## Screens

1. **First visit:** a heading, one line about the collection, four example questions.
2. **Ask:** the conversation on the left, the papers of the answer on the right. A citation number
   selects its paper. "Ask about this paper" limits the next question to it.
3. **Browse papers:** search without a written answer, using the same paper cards.

On narrow screens the papers open over the conversation.

## Visual rules

Warm paper background, near-black ink, one deep teal accent, Source Serif 4 for headings and paper
titles, Inter for everything else, hairline borders, no shadows or gradients. The tokens are at the
top of `scholarscout/static/app.css`.

## Source

Screens 1 and 2 were designed in Google Stitch (project `5809697055615499155`, screens
"Research Chat & Sources" and "Ask the Research", design system "ScholarScout"). The Browse view
reuses the card and input components. Suggestions in the mock-up that the app cannot do, such as
filtering by category in chat, were left out.
