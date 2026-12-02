# IMDb Movie Intelligence & RAG Chatbot

A movie question-answering assistant over 3K+ IMDb records. Movie descriptions are embedded with sentence-transformers and searched with FAISS, and GPT-4o-mini answers using only the retrieved context. Keyword-based routing sends director, actor, genre, rating and year queries to dedicated data filters, and open-ended questions go through semantic retrieval. The interface is built with Gradio.

## What it does
Ask questions in plain language, for example:
- "Recommend action movies above 8 IMDb rating"
- "Who directed Oppenheimer?"
- "Movies starring Tom Hanks"
- "Best comedy movies after 2015"
- "Find movies similar to The Dark Knight"
- "Give me some movie trivia"

## How it works
1. **EDA:** Explored 3,173 IMDb records: missing values, duplicates, rating, genre and director distributions, and relationships between rating, year, runtime and MetaScore.
2. **Movie documents:** Each record is turned into a text description (title, year, rating, certificate, genre, director, cast, MetaScore, duration).
3. **Chunking:** Descriptions are split into 250-character chunks with a 20-character overlap, giving 3,184 chunks.
4. **Embeddings and index:** Chunks are embedded with `all-MiniLM-L6-v2` and stored in a FAISS flat index for nearest-neighbor search.
5. **Retrieval and answers:** The top matches are passed to GPT-4o-mini with instructions to answer only from the retrieved context and to say so when the context is not enough.
6. **Intent routing:** Keyword and regex rules detect the type of question and send it to a handler: details, recommendations filtered by genre, rating and year, actor search, director search, trivia, or the general retrieval path.
7. **Interface:** A Gradio app with example queries.

## EDA highlights
- 3,173 movies; 411 duplicate rows were found.
- Average IMDb rating is about 6.9, average MetaScore about 66, and average runtime about 116 minutes.
- Most ratings fall between 6 and 8.
- Biography is the largest genre (868 movies), followed by Action (556) and Drama (416).
- IMDb rating and MetaScore are moderately positively correlated.

## Tech
Python, Pandas, NumPy, Matplotlib, Seaborn, Sentence Transformers, FAISS, OpenAI API (GPT-4o-mini), Gradio

## Run it
1. Open the notebook in Google Colab.
2. Upload the IMDb dataset as `IMDb_Dataset.csv` (the dataset is not included in this repo).
3. Run the cells in order. You will be prompted for your own OpenAI API key. It is not stored anywhere.
4. The last cell launches the Gradio app.

## Known limitations and next steps
- Duplicate rows were found in the EDA but are still in the search index, so some movies can appear more than once in results.
- Routing is rule-based, so unusual phrasing can be sent to the wrong handler.
- There is no conversation memory; each question is answered independently.
- There is no formal evaluation of retrieval quality yet. A small set of test questions would be the next step.
- API errors are handled in some places but not everywhere.

## License
Shared for portfolio purposes. All rights reserved.
