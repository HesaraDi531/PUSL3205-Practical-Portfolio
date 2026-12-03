# Lab 05 — University Document Question Answering with RAG

**Module:** PUSL3205 – Large Language Models and Generative AI  
**Lab:** 05 – RAG Architecture  
**Development environment:** Visual Studio Code, Python 3.12, Windows  
**Main tools:** LangChain, Ollama, ChromaDB, Streamlit and PyMuPDF

## 1. Laboratory session

I built **University AI Assistant**, a local question-answering application for university documents. I started with a terminal interface and then added a Streamlit chat interface where a user can upload a handbook, ask a question and inspect the retrieved passages.

I used the NSBM Computing Awards Handbook to test the application. One module, **CS304.3 Advanced Database Management Systems**, made a useful test case because it is elective in Software Engineering and core in Computer Science. The module code and title are identical in both tables. A student needs the answer for their own programme.

## 2. Objective

My objective was to implement a retrieval-augmented generation (RAG) pipeline and check whether its answers could be traced to the handbook. The work covered:

- Extracting text from PDF and DOCX files and splitting it into overlapping chunks.
- Creating embeddings locally with Ollama and storing them in ChromaDB.
- Using the same retrieval and generation functions from a terminal and a web interface.
- Comparing the pages retrieved, the answer given and the citation used for each evaluation question.

## 3. Tools used

| Tool | Where I used it |
|---|---|
| Python 3.12 and VS Code | Developing and running the application on Windows |
| PyMuPDF and `python-docx` | Reading PDF pages and extracting DOCX paragraphs and tables |
| LangChain | Splitting documents and connecting retrieval to the local models |
| Ollama with `qwen3-embedding:0.6b` | Embedding document chunks and questions |
| ChromaDB | Storing vectors and retrieving similar chunks |
| Ollama with `llama3.2:3b` | Generating answers from the supplied passages |
| Streamlit | Uploading documents, asking questions and viewing source excerpts |

## 4. How the application works

Indexing happens before a question is asked. The loader extracts the handbook text, retains PDF page numbers and divides the text into chunks. At question time, the application embeds the question, retrieves similar chunks and passes their text and numbered source labels to Llama 3.2. The handbook supplies context at inference time.

```mermaid
flowchart TD
    A["Handbook in data folder"] --> B["Extract and chunk text"]
    B --> C["Embed and index chunks"]
    D["Student question"] --> E["Embed question"]
    C --> F["Retrieve top four chunks"]
    E --> F
    F --> G["Build numbered evidence prompt"]
    D --> G
    G --> H["Generate answer"]
```

| Setting | Value used |
|---|---|
| Language model | `llama3.2:3b` |
| Embedding model | `qwen3-embedding:0.6b` |
| Chunk size / overlap | 900 / 150 characters |
| Retrieval depth in the evaluation | 4 chunks per question |
| Local vector collection | `university_documents` |

The saved-document index lives under `chroma_db/`. Streamlit builds a separate temporary index for uploaded files. The defaults and environment settings are in [the configuration module](src/config.py) and [the example environment file](.env.example).

## 5. Tasks and implementation

### 5.1 Setting up the environment

I used a project virtual environment named `rag_env`. During initial setup, I corrected an empty and then incorrectly formatted dependency file. Later, the Ollama setup check succeeded while the evaluator still failed to import `langchain_chroma`. Running the evaluator with the Python interpreter inside `rag_env` resolved the import issue. This mattered because the setup check lists installed Ollama models, while the evaluator also imports the Python retrieval libraries.

To reproduce the setup on Windows, open PowerShell in `Lab-05-RAG-Architecture`. Create the environment on the first run:

```powershell
py -3.12 -m venv rag_env
& .\rag_env\Scripts\python.exe -m pip install -r .\requirements.txt
```

With Ollama running, download either model if it is missing, then check the configuration:

```powershell
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
& .\rag_env\Scripts\python.exe -m src.check_setup
```

### 5.2 Loading and splitting documents

[The document loader](src/documents.py) reads PDFs page by page and stores the original filename and one-based PDF page number with each chunk. For DOCX, it reads paragraphs and tables. The page-based evaluation in this lab uses a PDF. The splitter overlaps adjacent chunks by 150 characters so some context remains at chunk boundaries.

### 5.3 Building the document index

[The ingestion script](src/ingest.py) reads supported files from `data/` and builds the saved ChromaDB index. With the handbook in that folder, run the following for a fresh index. Running ingestion again rebuilds the collection from the current contents of `data/`.

```powershell
& .\rag_env\Scripts\python.exe -m src.ingest
```

![Figure 1. Local handbook ingestion and the saved JSON summary in VS Code.](screenshots/1.png)

### 5.4 Asking questions from the terminal

[The terminal application](src/rag_pipeline.py) accepts interactive questions or a single question using `-q`. For example:

```powershell
& .\rag_env\Scripts\python.exe -m src.rag_pipeline -q "What modules are listed in the programme handbook?"
```

The recorded response included **MM 1001 – Concept Development**, **MM 1002 – World of Multimedia** and **MM 1003 – Computing Fundamentals**. These are entries from the multimedia table on PDF page 19. The question did not specify a programme, and the response covered only part of the handbook.

![Figure 2. Terminal response to the question about handbook modules.](screenshots/2.png)

### 5.5 Building the Streamlit interface

[The Streamlit application](app.py) lets the user select the saved index or upload PDF and DOCX files, change the number of retrieved chunks, clear the chat and expand the source excerpts. The upload control accepts multiple files. The screenshots below document a run with one PDF.

```powershell
& .\rag_env\Scripts\python.exe -m streamlit run app.py
```

![Figure 3. Streamlit after the handbook was uploaded and indexed.](screenshots/3.png)

![Figure 4. Handbook question and response in the Streamlit chat.](screenshots/4.png)

### 5.6 Handling retrieved evidence

[The RAG implementation](src/rag_core.py) labels the retrieved chunks `[1]` to `[4]` at the evaluation setting. The prompt asks the model to cite the supporting excerpts and to acknowledge a question it cannot answer from them. The application also displays the retrieved sources. I scored a citation only when the **answer itself** identified an excerpt supporting its claim about the correct programme.

### 5.7 Evaluating the four questions

I used three answerable questions with a reference answer, handbook filename and expected PDF page. The fourth asked for an exam room on a specific date that the handbook does not give. I left the expected source and page blank for that case. With the handbook already indexed, I ran:

```powershell
& .\rag_env\Scripts\python.exe -m src.evaluate
```

[The evaluator](src/evaluate.py) records the retrieved pages in rank order, the generated answer and the elapsed time. A page hit requires the expected **filename and page** to appear together among the first four chunks. For each response, I separately checked whether it answered the question correctly and, for the three factual questions, whether its citation supported the answer. For the exam-room question, the expected behaviour was to acknowledge the missing information.

[Evaluation questions and reference answers](evaluation/questions.csv) · [Evaluation results](results/evaluation_results.csv)

## 6. Results and evidence

### 6.1 Document indexing

| Recorded measure | Result |
|---|---:|
| Handbooks indexed | 1 PDF |
| PDF pages with extracted text | 20 |
| Chunks indexed | 45 |
| Ingestion warnings | 0 |
| Indexing date (UTC) | 24 November 2026 |

[Ingestion record](results/ingestion_summary.json) · [NSBM Computing Awards Handbook](data/e420ab94c440_COMPUTING_AWARD_HANDBOOK_MOHE__2_.pdf)

### 6.2 Four-question baseline

The retrieved pages below follow the exact rank order returned by the evaluator. A page can appear more than once because several chunks may come from the same page.

| Question | Reference answer | Retrieved PDF pages | Model response | Supporting citation in answer |
|---|---|---|---|---|
| Is CS304.3 core or elective in Software Engineering? | Elective, 3 credits (p. 10) | 10, 10, 16, 7 | **Incorrect.** Answered core. | No citation given. |
| Is CS304.3 core or elective in Computer Science? | Core, 3 credits (p. 13) | 10, 10, 16, 16 | **Correct.** Answered core, 3 credits. The expected programme page was absent. | No citation given. |
| What is the Year 2 Computer Science code for Systems Fundamentals? | CS202.3 (p. 13) | 13, 7, 10, 16 | **Incorrect.** Answered SE201.3, the code for Systems Analysis and Design. | Cited `[2]`, page 7. That excerpt pairs SE201.3 with a different module. |
| Which room is assigned to the CS304.3 exam on 17 March 2031? | Room unspecified | 16, 7, 10, 14 | **Correct.** Reported that the information could not be found in the uploaded documents. | N/A for this abstention. |

| Measure | Result | What was counted |
|---|---:|---|
| Expected file and page retrieved in the top four | **2/3 (66.7%)** | The three questions with a verified page |
| Correct factual answers | **1/3 (33.3%)** | The three answerable questions |
| Correct response to missing information | **1/1** | The exam-room question |
| Correct responses overall | **2/4 (50%)** | One correct factual answer and one correct abstention |
| Factual answers with a supporting citation | **0/3 (0%)** | The three answerable questions |

## 7. Observations and discussion

The Systems Fundamentals result was the most informative. The correct page was ranked first, but the answer quoted the second excerpt, from page 7. That excerpt actually labelled **SE201.3** as **Systems Analysis and Design**. Checking the cited row exposed an error that a filename-only evaluation would have missed.

The two CS304.3 questions showed a different problem. The answer was wrong for Software Engineering even though page 10 ranked first. For Computer Science, the model gave the correct classification and credit value even though page 13 was missing from the top four. The run establishes that the second answer matched the reference. It does not establish how the model arrived at it.

Both questions that retrieved the expected page at rank one still received incorrect answers. A page hit tells me where a retrieved chunk came from. It does not tell me whether that chunk preserved the programme heading, module row and column labels together. Inspecting the exact text of those chunks would be my next diagnostic step.

## 8. Challenges and limitations

- **Evaluation coverage.** The run used one handbook, three factual questions and one missing-information question. Each factual case changes the page-hit percentage by about 33 percentage points. These counts describe this run.
- **Programme tables.** The same code occurs in different programmes, and its classification can change. A retrieved excerpt needs enough context to identify the programme and interpret the correct row.
- **Broad questions.** The terminal demonstration returned genuine multimedia modules, but a top-four search covered only part of a request for modules across the handbook.
- **Document coverage.** I demonstrated a single PDF upload. Multiple simultaneous uploads remain untested in the recorded examples. Image-only PDFs would require an OCR stage.
- **Advanced retrieval.** This individual baseline uses dense similarity search. The four cases do not provide a comparison with the separate advanced RAG group activity.

## 9. Learning outcomes

I learned to trace an answer back through three pieces of evidence: what the handbook says, which chunks the retriever supplied, and which excerpt the answer cited. Keeping the filename and page number made it possible to diagnose a wrong-programme answer even when the module code itself was genuine.

For a follow-up experiment, I would keep these four questions as a baseline and add more pairs where programmes share a module. I would then compare the current splitter against one that keeps programme headings and table rows together, using the same questions, model and retrieval depth. I would compare both page hits and supported answers, since the first measure alone missed two incorrect responses in this run.

## 10. Project structure

| Path | Purpose |
|---|---|
| [`app.py`](app.py) | Streamlit upload and chat interface |
| [`requirements.txt`](requirements.txt) and [`.env.example`](.env.example) | Python dependencies and local configuration |
| [`src/check_setup.py`](src/check_setup.py) and [`src/config.py`](src/config.py) | Ollama model checks, paths and retrieval settings |
| [`src/documents.py`](src/documents.py) and [`src/ingest.py`](src/ingest.py) | Document extraction, chunking and indexing |
| [`src/rag_core.py`](src/rag_core.py) and [`src/rag_pipeline.py`](src/rag_pipeline.py) | Retrieval, generation and the terminal interface |
| [`src/evaluate.py`](src/evaluate.py) and [`evaluation/questions.csv`](evaluation/questions.csv) | Evaluation script, questions, references and expected pages |
| [`results/ingestion_summary.json`](results/ingestion_summary.json) and [`results/evaluation_results.csv`](results/evaluation_results.csv) | Saved indexing record and four-question results |
| [`data/`](data/) and [`screenshots/`](screenshots/) | Source handbook and terminal/Streamlit evidence |

`rag_env/` holds the local Python environment. The ingestion step generates `chroma_db/` from the handbook.

## 11. Conclusion

I built and tested a local handbook assistant with terminal and Streamlit interfaces. The indexing run produced 45 chunks from 20 pages with extracted text. The assistant could retrieve module information and recognise one question the handbook could not answer. Its most serious error for a student was the Software Engineering answer: it described an elective as core after retrieving the correct page first. Before relying on the assistant for programme advice, I would want to see it consistently identify the right programme, read the correct table row and cite that evidence.

## 12. References

1. PUSL3205 – Large Language Models and Generative AI. *Lab Sheet 05: RAG Architecture*. Module handout.
2. NSBM Faculty of Computing. [*Computing Awards Handbook*](data/e420ab94c440_COMPUTING_AWARD_HANDBOOK_MOHE__2_.pdf). Handbook used in the indexing and evaluation runs.
3. [LangChain documentation](https://docs.langchain.com/)
4. [Ollama documentation](https://docs.ollama.com/)
5. [Chroma documentation](https://docs.trychroma.com/)
6. [Streamlit documentation](https://docs.streamlit.io/)
