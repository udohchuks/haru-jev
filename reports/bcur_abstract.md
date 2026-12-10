# BCUR 2027 Abstract

**Title:** Teaching Full-Duplex Voice AI When to Act

## Abstract

Full-duplex voice AI systems listen and speak at the same time. People can interrupt and talk at a natural pace instead of taking rigid turns. Getting these assistants to take real-world actions, such as looking up records or flagging an urgent request, is much harder. Developers today face a difficult trade-off. Retraining the voice model to fire commands on its own often triggers false actions when a speaker hesitates or changes direction mid-sentence. Transcribing every spoken turn for a separate text-based AI avoids that trap, but it adds noticeable lag and strips away vocal cues like hesitation or urgency.

This project asks how a live voice assistant can act accurately in real time without transcribing speech or rebuilding its core voice model. Our solution separates speaking from deciding. We pair an existing full-duplex voice model (Haru-4B) with d1, a decision model built to choose among defined options rather than generate free-form text. While a standard language model writes answers word by word, a decision model weighs every candidate action at once and scores its confidence in each. Using that score, the assistant acts only when confident and holds back while a speaker is still unclear. It can also handle brand-new options right away without retraining.

Our prototype avoids running a second audio pipeline to drive these choices. Instead, a lightweight bridge taps straight into the live listening signals Haru-4B already creates and feeds them to the decision model. Because nothing is decoded to text or processed twice, the system stays fast and compact. We train this connection in two stages. First, we train the bridge to translate those speech signals for the decision model while leaving Haru-4B unchanged. Second, we make small adjustments so Haru-4B folds each action's result directly back into its ongoing speech without pausing.

To date, we have built the full prototype and tested it end to end. Live conversation, background decision-making, and real-time actions now run together as one system. Ongoing evaluation checks how closely the system's confidence scores track its accuracy. We are also testing how well the prototype holds up across new tools, new speakers, and diverse accents.

Voice assistants are moving past casual chat into healthcare, customer support, and accessibility, where acting prematurely or freezing mid-sentence breaks trust. A live voice model that knows when to act, when to hold back, and when to bring in a human becomes a tool people can rely on. Because new actions and safety rules can be added at any time, the same design adapts to new settings at low cost.
