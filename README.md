# PUSL3205 — Large Language Models and Generative AI

## Individual Practical Portfolio

This repository documents my work across six laboratory sessions. It includes the notebooks, source code, datasets, model outputs, screenshots and reflections used to assess each practical. I developed the notebook experiments in Google Colab and the local RAG and agent applications in Visual Studio Code on Windows.

[Read my final reflection](Final-Reflection.md)

## Laboratory index

| Lab | Practical | Main evidence |
|---|---|---|
| 01 | Sentiment classification with traditional machine learning | [Lab report](Lab-01-Machine-Learning/README.md) · [Model comparison](Lab-01-Machine-Learning/results/model-comparison.csv) |
| 02 | AI in everyday challenges — The Busy Student | [Individual reflection](Lab-02-LLM-Everyday-Life/Lab-02-README.md) · [StudyFlow presentation](Lab-02-LLM-Everyday-Life/group-activity/StudyFlow-presentation.pptx) |
| 03 | Developing a tiny Transformer language model | [Lab report](Lab-03-Tiny-Transformer/Lab-03-README-Final.md) · [Depth comparison](Lab-03-Tiny-Transformer/results/07-model-comparison.csv) |
| 04 | Fine-tuning an instruction model with QLoRA | [Lab report](Lab-04-LoRA-Fine-Tuning/README.md) · [Scored before-and-after answers](Lab-04-LoRA-Fine-Tuning/results/original-vs-finetuned.csv) |
| 05 | University document question answering with RAG | [Lab report](Lab-05-RAG-Architecture/README.md) · [Scored evaluation](Lab-05-RAG-Architecture/results/evaluation_results.csv) |
| 06 | Building a tool-using university assistant | [Lab report](Lab-06-AI-Agents/README.md) · [Execution screenshots](Lab-06-AI-Agents/screenshots/) |

## Lab 01 — Sentiment classification

I combined Amazon, IMDb and Yelp reviews from the UCI Sentiment Labelled Sentences dataset. After cleaning and deduplication, 2,970 of the original 3,000 reviews remained. I compared Bag-of-Words and TF-IDF features with logistic regression and linear SVM classifiers. Five-fold cross-validation on the training set selected TF-IDF with a linear SVM.

| Measure | Result |
|---|---:|
| Training reviews | 2,376 |
| Held-out reviews | 594 |
| Correct test predictions | 505 |
| Test accuracy | 85.02% |
| Macro F1 | 85.01% |

Of the 89 errors, 51 were negative reviews labelled positive. That matters for a business using the classifier to find complaints. The new-sentence test also showed that the model could recognise “The food was not good at all” while missing the negative meaning of “I would never recommend this product.”

[Executed notebook](Lab-01-Machine-Learning/notebooks/LabSheet_1.ipynb) · [Confusion matrix](Lab-01-Machine-Learning/results/confusion-matrix.png) · [New-sentence predictions](Lab-01-Machine-Learning/results/new-sentence-predictions.csv)

## Lab 02 — The Busy Student and StudyFlow

Group 5 explored how a student could decide what to finish before Friday while balancing lectures, coursework and group commitments. I developed **StudyFlow** as my individual concept for this scenario.

The presentation includes a week-view mock-up. It suggests using a free hour for assignment testing and lets the student choose **Change plan**. A group meeting might take that hour, or the student might already have finished testing. I proposed using timetable rules to detect clashes and an LLM to explain the available options. A useful next test would be to observe a student revising the plan after a meeting moves.

[StudyFlow concept](Lab-02-LLM-Everyday-Life/StudyFlow-concept.pdf) · [Presentation and mock-up](Lab-02-LLM-Everyday-Life/group-activity/StudyFlow-presentation.pptx) · [Group activity records](Lab-02-LLM-Everyday-Life/group-activity/)

## Lab 03 — Training a tiny Transformer

I trained a character-level, decoder-only Transformer on 1,500 TinyStories. I split the data by story before constructing sequences and built the vocabulary using the training text. The model used token and positional embeddings, masked multi-head attention, feed-forward layers, residual connections and layer normalisation.

| Recorded comparison | Layers | Attention heads | Validation loss | Perplexity |
|---|---:|---:|---:|---:|
| Baseline | 2 | 4 | 2.0697 | 7.9222 |
| Deeper model | 3 | 4 | 2.0227 | 7.5585 |

Both models completed six rounds of sampled training mini-batches. The three-layer model achieved lower perplexity in this run, although its generated text still lost the thread of the story. The saved samples show what the difference in loss meant when reading the output.

[Executed notebook](Lab-03-Tiny-Transformer/notebooks/LabSheet_3.ipynb) · [Generated stories and evaluation outputs](Lab-03-Tiny-Transformer/results/) · [Saved models](Lab-03-Tiny-Transformer/saved-model/)

## Lab 04 — Fine-tuning with QLoRA

I adapted `Qwen/Qwen2.5-0.5B-Instruct` to answer policy questions about a fictional computer shop, ByteBridge Computers. The recorded experiment used 4-bit QLoRA on a Tesla T4, with 40 training examples, four validation examples and ten unseen test questions.

| Measure | Recorded result |
|---|---:|
| Training epochs | 10 |
| Overall reported training loss | 0.7887 |
| Lowest validation loss | 1.0221 at epoch 7 |
| Final validation loss | 1.0382 |
| Original model, manual scoring | **1/10 correct (10%)** |
| Fine-tuned model, manual scoring | **4/10 correct (40%)** |

The three gains were the free-delivery threshold, the laptop discount question and the diagnostic fee. The adapted model still offered an invented instalment plan. It also answered the Sunday-opening question with “Yes. The shop is closed on Sundays.” That contradiction earned zero because a customer could not reliably decide whether to visit.

The repository contains the training history, saved adapter and recorded reload output. Reproducing the full training run from a fresh kernel still requires restoring the missing trainer setup cell.

[Notebook](Lab-04-LoRA-Fine-Tuning/notebooks/LabSheet_4.ipynb) · [Scored answers and notes](Lab-04-LoRA-Fine-Tuning/results/original-vs-finetuned.csv) · [Training history](Lab-04-LoRA-Fine-Tuning/results/training-history.csv) · [Saved adapter](Lab-04-LoRA-Fine-Tuning/saved-adapter/)

## Lab 05 — University handbook question answering with RAG

I built a local question-answering application using LangChain, ChromaDB, Ollama and Streamlit. The pipeline used `qwen3-embedding:0.6b` for embeddings and `llama3.2:3b` for generation. The ingestion run indexed **20 text pages from one handbook into 45 chunks**, with no warnings.

I evaluated four questions. Three had verified answer pages. The fourth asked for an exam room that the handbook does not specify.

| Evaluation measure | Result |
|---|---:|
| Correct file and page retrieved in the top four | **2/3 (66.7%)** |
| Correct factual answers | **1/3** |
| Correct response to unavailable exam-room information | **1/1** |
| Correct responses overall | **2/4 (50%)** |
| Factual answers with a supporting citation | **0/3** |

Both questions that retrieved the expected page at rank one still received incorrect answers. For **Systems Fundamentals**, the first result came from the correct Computer Science page, but the model cited page 7 and returned `SE201.3`, the code for Systems Analysis and Design. The expected code was `CS202.3`. Scoring retrieval, answer correctness and citation support separately exposed that failure.

This baseline covers four questions from one handbook. A multi-document test and a comparison of advanced retrieval methods would require further runs.

[Streamlit application](Lab-05-RAG-Architecture/app.py) · [Ingestion record](Lab-05-RAG-Architecture/results/ingestion_summary.json) · [Evaluation questions](Lab-05-RAG-Architecture/evaluation/questions.csv) · [Scored results](Lab-05-RAG-Architecture/results/evaluation_results.csv)

## Lab 06 — Tool-using university assistant

I used LangChain and Ollama to give a local model access to calculator and desktop tools, SQLite memory, handbook retrieval and Google Calendar. The Python evidence includes a saved Notepad message, memory recall after a restart and a Calendar event result after approval.

In n8n, the university search tool returned a Computer Science passage from handbook page 13. A separate Gmail execution returned a message ID with the `SENT` label. The workflow screenshot also shows a Google Sheets lookup, Calendar tools and a human-review branch. The remaining integration test is one request that updates a student row, creates a Google Doc and sends a notification containing its link.

[Python tool implementations](Lab-06-AI-Agents/src/) · [Saved note](Lab-06-AI-Agents/workspace/notepad_note.txt) · [n8n RAG output](Lab-06-AI-Agents/screenshots/8.png) · [Gmail result](Lab-06-AI-Agents/screenshots/9.png) · [Workflow view](Lab-06-AI-Agents/screenshots/10.png)

## Overall conclusion

The most useful comparisons came from keeping individual errors beside the headline results. The Lab 01 classifier missed complaints despite 85.02% test accuracy. The Lab 04 adapter learned three additional policy answers and still invented a payment plan. In Lab 05, the correct page ranked first twice and both answers were wrong. These cases changed what I would record in a future project: the user's question, the expected outcome, the evidence available to the model and the answer or action the user actually received.

[Final reflection across all six labs](Final-Reflection.md)

## References and acknowledgements

- PUSL3205 module laboratory sheets and teaching materials.
- [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)
- [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
- [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Hugging Face PEFT](https://huggingface.co/docs/peft/) and [TRL](https://huggingface.co/docs/trl/)
- [LangChain](https://docs.langchain.com/), [Ollama](https://docs.ollama.com/), [Streamlit](https://docs.streamlit.io/) and [n8n](https://docs.n8n.io/)
