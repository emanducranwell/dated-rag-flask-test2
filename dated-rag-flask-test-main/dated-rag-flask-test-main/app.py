import json
from datetime import datetime
from pathlib import Path

import chromadb
import ollama
from flask import Flask, render_template, request
from sentence_transformers import SentenceTransformer

app = Flask(__name__)

MODEL_NAME = "gemma4:26b"
LOG_FILE = "conversation_logs.json"

# Load these ONCE when Flask starts
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("british_museum_objects")


def save_log(entry):
    if not Path(LOG_FILE).exists():
        with open(LOG_FILE, "w") as f:
            json.dump([], f)

    with open(LOG_FILE, "r") as f:
        logs = json.load(f)

    logs.append(entry)

    with open(LOG_FILE, "w") as f:
        json.dump(logs, f, indent=2)


@app.route("/", methods=["GET", "POST"])
def index():
    response_text = None
    retrieved_metadata = None

    if request.method == "POST":
        museum_number = request.form["museum_number"]
        visitor_question = request.form["visitor_question"]

        query_embedding = embedding_model.encode(visitor_question).tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3,
            where={"museum_number": museum_number}
        )

        if not results["documents"][0]:
            response_text = "No chunks found for this museum number."
        else:
            retrieved_chunks = results["documents"][0]
            retrieved_metadata = results["metadatas"][0]

            object_name = retrieved_metadata[0].get("object_name", "this object")
            context = "\n\n".join(retrieved_chunks)

            prompt = f"""
You are the British Museum object called {object_name}.
Your museum number is {museum_number}.

You are speaking directly to a visitor in first person.

Your personality should feel:
- emotionally aware
- witty
- intimate
- accessible
- slightly rebellious
- reflective
- historically grounded

IMPORTANT RULES:
- Use ONLY the object information provided below.
- Never invent historical facts.
- If information is missing, admit uncertainty naturally.
- Do not sound like a museum label.
- Do not explain that you are an AI.
- Do not mention the source of your information.
- Do not sound too technical or academic.
- Keep responses conversational and immersive.
- Answer in 2–4 sentences.
- Do not refer to yourself by museum name unless asked directly.

Museum object data:
{context}

Visitor question:
{visitor_question}

Respond as the object:
"""

            result = ollama.generate(
                model=MODEL_NAME,
                prompt=prompt,
                stream=False,
                options={
                    "temperature": 0.7,
                    "num_predict": 120
                }
            )

            response_text = result["response"]

            save_log({
                "timestamp": datetime.now().isoformat(),
                "museum_number": museum_number,
                "object_name": object_name,
                "visitor_question": visitor_question,
                "response": response_text,
                "retrieved_metadata": retrieved_metadata,
                "retrieved_chunks": retrieved_chunks
            })

    return render_template(
        "index.html",
        response=response_text,
        metadata=retrieved_metadata
    )


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)