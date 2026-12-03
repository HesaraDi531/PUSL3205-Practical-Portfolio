# Final reflection on the PUSL3205 practical portfolio

The result I remember most from the first lab is a sentence my best classifier got wrong. By the last lab, I had seen a similar problem in a different form: an agent could call a tool and still give the user the wrong impression about what it had found. Across the six practicals, I learned to inspect what happened between the original question and the final answer.

## Lab 01 · Sentiment classification

I compared Bag-of-Words and TF-IDF with logistic regression and a linear SVM on Amazon, IMDb and Yelp reviews. Five-fold cross-validation selected TF-IDF with the linear SVM. It correctly classified 505 of 594 held-out reviews, giving 85.02% accuracy. Of the 89 errors, 51 were negative reviews labelled positive. Someone using the classifier to find customer complaints would miss those reviews.

In the separate new-sentence test, the model recognised “The food was not good at all” as negative but labelled “I would never recommend this product” positive. Both sentences contained a negative cue. Seeing the two predictions together gave me a reason to test several ways of expressing criticism before trusting the model on new reviews. [Model comparison](Lab-01-Machine-Learning/results/model-comparison.csv) · [New-sentence predictions](Lab-01-Machine-Learning/results/new-sentence-predictions.csv)

## Lab 02 · Designing for a busy student

In Group 5’s Busy Student scenario, the difficult question was what a student could realistically finish before Friday. My individual concept, StudyFlow, suggests an hour of assignment testing and puts **Change plan** beside the suggestion. A student might know that testing is already finished or that a group meeting has taken the hour.

This helped me decide which parts of the design needed an LLM. Timetable logic could check whether two events overlap. The model could explain the options, and the student could decide what to move. The mock-up demonstrates that choice. I would need to watch a student revise a disrupted week before claiming that the planner helped. [StudyFlow concept](Lab-02-LLM-Everyday-Life/StudyFlow-concept.pdf) · [Presentation and mock-up](Lab-02-LLM-Everyday-Life/group-activity/StudyFlow-presentation.pptx)

## Lab 03 · Training a tiny Transformer

Building a character-level model made next-token prediction concrete. I shifted each target by one character and used a causal mask so that the model could use only the current and preceding characters. Splitting by story before creating sequences also helped me understand how overlapping passages could otherwise make validation misleading.

Adding a third layer reduced validation perplexity from 7.92 to 7.56 in the recorded comparison. Reading the continuations of “Once upon a time” showed the limit of that improvement. The two-layer model ran the prompt straight into “timecelelle”. The three-layer model produced fragments such as “They ton!” and still lost the thread of the story. I would keep generated samples beside the loss curves when reporting a short training experiment. [Depth comparison](Lab-03-Tiny-Transformer/results/07-model-comparison.csv) · [Two-layer samples](Lab-03-Tiny-Transformer/results/05-generated-stories.txt) · [Three-layer sample](Lab-03-Tiny-Transformer/results/09-experiment-generated-story.txt)

## Lab 04 · Adapting a model to shop policies

Using 4-bit QLoRA, I adapted Qwen2.5-0.5B-Instruct on a Tesla T4 with 40 training pairs from the fictional ByteBridge shop. Validation loss reached its lowest value at epoch seven, but only four examples contributed to validation. The ten unseen questions gave me a clearer view of what a customer would hear.

The original model scored **1/10**, and the adapted model scored **4/10**. The adapted model supplied the correct free-delivery threshold of LKR 25,000 and diagnostic fee of LKR 1,500. It also offered monthly instalments with a 5% discount even though the shop offered no instalment plan.

The Sunday-opening question affected how I scored the answers. The adapted response said, “Yes. The shop is closed on Sundays.” A customer asking whether they could visit would receive conflicting instructions, so I gave the answer zero. For a future shop assistant, I would keep examples like this alongside the training curve and use a maintained inventory source for questions about today’s stock. [Scored before-and-after answers](Lab-04-LoRA-Fine-Tuning/results/original-vs-finetuned.csv) · [Loss curve](Lab-04-LoRA-Fine-Tuning/results/training-loss.png)

## Lab 05 · Answering from a university handbook

The local RAG pipeline indexed 20 text pages from one handbook into 45 chunks. A broad question about modules returned multimedia entries, including MM 1001, Concept Development, on page 19. I then tested three questions with verified answer pages and a fourth about an exam room the handbook does not specify.

The expected file and page appeared in the top four for **2/3 factual questions**. Both times the correct page ranked first, and both answers were wrong. The Systems Fundamentals response showed how this happened in one case. The model cited page 7 and gave `SE201.3`, although its own excerpt labelled that code *Systems Analysis and Design*. The expected answer was `CS202.3` on page 13.

Across all four cases, **2/4 responses were correct**: one factual answer and the response acknowledging the missing room information. **0/3 factual answers** cited a passage supporting their answer. In a follow-up run, I would inspect whether each chunk kept the programme heading, module row and column labels together. A page number tells me where the chunk came from. I still need to read the chunk to find out what evidence the model actually received. [Evaluation questions](Lab-05-RAG-Architecture/evaluation/questions.csv) · [Scored responses](Lab-05-RAG-Architecture/results/evaluation_results.csv)

## Lab 06 · Giving an agent tools

The calculator trace showed the expression `5+3+56` and the result `64`. Other runs gave me ways to check actions outside the chat window. The words “Hello Students” appeared in the saved Notepad file, SQLite returned a remembered name after the program restarted, and the Calendar tool returned an event link after approval.

The most revealing output came from a PDF search. The tool reported “Directory not found within workspace.” The agent then told the user there were no PDFs. The contents of that directory were still unknown. I would test this failure alongside a search of a genuinely empty folder because those situations need different responses. [Saved note](Lab-06-AI-Agents/workspace/notepad_note.txt) · [Desktop tool trace](Lab-06-AI-Agents/screenshots/6.png) · [Memory after restart](Lab-06-AI-Agents/screenshots/7.png) · [Calendar confirmation](Lab-06-AI-Agents/screenshots/3.png)

In n8n, a specific request for Computer Science modules retrieved the page 13 passage that mattered in Lab 05. The Gmail node also returned a message ID with the `SENT` label. Those screenshots support individual tool results. To demonstrate the complete workflow, I would follow one fictional student request through a changed spreadsheet row, a newly created document and a notification containing the same document link. [RAG result](Lab-06-AI-Agents/screenshots/8.png) · [Gmail result](Lab-06-AI-Agents/screenshots/9.png) · [Workflow view](Lab-06-AI-Agents/screenshots/10.png)

## What I would carry into my next project

I would record the exact question, expected result and observed output together from the first test. In Lab 01 that means keeping the mislabelled review. In Lab 05 it means keeping the retrieved excerpt and the citation actually used. In Lab 06 it means checking the resulting file, record or event. For a future university assistant, my first three tests would be a question with a verified source, a question the handbook cannot answer and a calendar change the user declines. Each tests a different part of whether a student could rely on the system.
