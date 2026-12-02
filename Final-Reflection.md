# Final reflection on the PUSL3205 practical portfolio

The result I would remember from the first lab is a sentence my best classifier got wrong. By the last lab, I could see a similar problem in a different form. An agent could call the right kind of tool and still give the user the wrong impression about what it had found. Across the six practicals, I learned to check what happened between the original question and the final answer.

## Lab 01 · Sentiment classification

I compared Bag-of-Words and TF-IDF with logistic regression and a linear SVM on Amazon, IMDb and Yelp reviews. Five-fold cross-validation on the training data selected TF-IDF with the linear SVM. It correctly classified 505 of 594 held-out reviews (85.02%). The confusion matrix showed why the other 89 mattered. The model labelled 51 negative reviews as positive, so someone using it to find complaints would miss those reviews. In the separate new-sentence test, it recognised “The food was not good at all.” as negative but labelled “I would never recommend this product.” positive. Both contained an explicit negative cue. Seeing the two predictions together gave me a reason to test several ways of expressing criticism. [Model comparison][comparison] · [New-sentence predictions][sentences] · [Confusion matrix, error log and other outputs][classification]

## Lab 02 · Designing for a busy student

In Group 5’s *Busy Student* scenario, the difficult question was what a student could realistically finish before Friday. My individual write-up explores this through *StudyFlow*. The text mock-up suggests an hour of assignment testing and puts **Change plan** beside that suggestion. A student might know that testing is already finished or that a group meeting has taken that hour. I would use timetable logic to detect a clash and the LLM to explain the options. The sample prompts and mock-up illustrate that design choice. I would need to watch a student revise a disrupted week before claiming the planner helped. [StudyFlow concept, illustrative prompts and mock-up][studyflow]

## Lab 03 · Training a tiny Transformer

Building a character-level Transformer on 1,500 TinyStories made the prediction task concrete. I shifted each target by one character and used a causal mask so the model could only use preceding characters and the current one. Adding a third layer reduced validation perplexity from 7.92 to 7.56 in the recorded comparison. I could see the limits of that improvement by reading both continuations of “Once upon a time”. The two-layer model ran the prompt straight into “timecelelle”. The three-layer version produced fragments such as “They ton!” but still lost the thread of the story. With six rounds of sampled mini-batches per model, I would keep the samples beside the loss curves whenever I report this result. [Depth comparison][depth] · [Two-layer samples][stories2] · [Three-layer sample][stories3] · [Training and evaluation outputs][transformer]

## Lab 04 · Adapting a model to shop policies

Using 4-bit QLoRA, I adapted Qwen2.5-0.5B-Instruct on a Tesla T4 with 40 training pairs from the fictional ByteBridge shop. The validation loss reached its lowest value at epoch seven, but only four examples contributed to validation. The ten unseen questions gave me a better way to judge what a customer would hear. The adapted model supplied the correct free-delivery threshold of LKR 25,000 and diagnostic fee of LKR 1,500. It also offered monthly instalments with a 5% discount, although the shop offered no instalment plan. For a customer deciding whether they can afford a purchase, that one answer matters more than the downward training curve. I would check each policy against its reference and use a maintained inventory source for questions about today’s stock. [Before-and-after answers with reference policies][loracmp] · [Loss curve][loraloss] · [Training outputs][lora]

## Lab 05 · Answering from a university handbook

The local retrieval-augmented generation (RAG) pipeline indexed 20 text pages from one handbook into 45 chunks with no ingestion warnings. In both the terminal and Streamlit, a broad question about handbook modules brought up multimedia modules. I could verify **MM 1001, Concept Development**, on page 19. Page 13 contains a separate Computer Science table. A student asking about that programme would still need a different answer. This changed how I would evaluate retrieval. For each test question, I would record the programme, the expected page and the module codes that a complete answer should contain. The saved run covers one handbook, and the portfolio has no scored question set yet. [Ingestion record][ingest] · [Terminal and upload screenshots][ragshots] · [Streamlit answer][ragqa] · [Source handbook, pp. 13 and 19][handbook]

## Lab 06 · Giving an agent tools

The Python calculator trace shows the expression `5+3+56` and the result `64`. Other runs gave me ways to check actions beyond the chat window. The words “Hello Students” appear in the saved Notepad file, SQLite returned a remembered name after the program restarted, and the Calendar tool returned an event link after approval. The most revealing output came from a PDF search. The tool reported “Directory not found within workspace.” The agent then told the user there were no PDFs. The contents of that directory were still unknown. I would test this failure alongside an actual empty-folder search because the user needs a different response in each case. [Calculator trace][calc] · [Desktop tool calls][desktop] · [Saved note][note] · [Memory after restart][memory] · [Calendar confirmation][calendar]

In n8n, a more specific request for Computer Science modules retrieved the page 13 passage that mattered in Lab 05. The Gmail node also returned a message ID with the `SENT` label. Those screenshots show individual tool results. The workflow view shows Sheets and Calendar nodes, while a complete run from one request through a record update, document creation and notification still needs evidence. [RAG search output][n8nrag] · [Gmail result][gmail] · [Workflow view][workflow]

## What I would carry into my next project

I would keep the user’s exact question, the expected result and the observed output together from the first test. In Lab 01 that means keeping the mislabelled review. In Lab 05 it means keeping the handbook page. In Lab 06 it means keeping the tool response and checking the resulting file or event. For a future university assistant, my first three tests would be a question with a known source, a question the handbook cannot answer and a calendar change the user declines. Each would tell me something different about whether a student could rely on the assistant.


[comparison]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-01-Machine-Learning/results/model-comparison.csv
[sentences]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-01-Machine-Learning/results/new-sentence-predictions.csv
[classification]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/tree/14893046ac562cf34780c3ab487d69450fe2c337/Lab-01-Machine-Learning/results
[studyflow]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-02-LLM-Everyday-Life/Lab-02-README.md
[depth]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-03-Tiny-Transformer/results/07-model-comparison.csv
[stories2]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-03-Tiny-Transformer/results/05-generated-stories.txt
[stories3]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-03-Tiny-Transformer/results/09-experiment-generated-story.txt
[transformer]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/tree/14893046ac562cf34780c3ab487d69450fe2c337/Lab-03-Tiny-Transformer/results
[loracmp]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-04-LoRA-Fine-Tuning/results/original-vs-finetuned.csv
[loraloss]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-04-LoRA-Fine-Tuning/results/training-loss.png
[lora]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/tree/14893046ac562cf34780c3ab487d69450fe2c337/Lab-04-LoRA-Fine-Tuning/results
[ingest]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-05-RAG-Architecture/results/ingestion_summary.json
[ragshots]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/tree/14893046ac562cf34780c3ab487d69450fe2c337/Lab-05-RAG-Architecture/screenshots
[ragqa]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-05-RAG-Architecture/screenshots/4.png
[handbook]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-05-RAG-Architecture/data/e420ab94c440_COMPUTING_AWARD_HANDBOOK_MOHE__2_.pdf
[desktop]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-06-AI-Agents/screenshots/6.png
[memory]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-06-AI-Agents/screenshots/7.png
[calendar]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-06-AI-Agents/screenshots/3.png
[n8nrag]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-06-AI-Agents/screenshots/8.png
[gmail]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-06-AI-Agents/screenshots/9.png
[workflow]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-06-AI-Agents/screenshots/10.png
[note]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-06-AI-Agents/workspace/notepad_note.txt
[calc]: https://github.com/HesaraDi531/PUSL3205-Practical-Portfolio/blob/14893046ac562cf34780c3ab487d69450fe2c337/Lab-06-AI-Agents/screenshots/1.png
