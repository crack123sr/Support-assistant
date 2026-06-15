

import os
from pathlib import Path
import pandas as pd
import numpy as np
import faiss
import requests
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from sentence_transformers import SentenceTransformer



DATA_FOLDER = "data"
TICKETS_FILE = "support_tickets/support_tickets.csv"
OUTPUT_FILE = "support_tickets/output.csv"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = "openai/gpt-oss-120b:free"  
API_TIMEOUT = 20  
MAX_RETRIES = 2
RETRY_DELAY = 1  
BATCH_CHECKPOINT = 10  





def load_articles(folder):
    import re
    articles = []
    for file in Path(folder).rglob("*.md"):
        try:
            text = file.read_text(encoding="utf-8", errors="ignore")
            text = re.sub(r'!\[.*?\]\(.*?\)', '', text)
            text = re.sub(r'https?://\S+', '', text)
            text = re.sub(r'<.*?>', '', text)
            articles.append({"path": str(file), "content": text})
        except Exception as e:
            print("Error:", file, e)
    return articles



def chunk_text(text, chunk_size=500):
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]



articles = load_articles(DATA_FOLDER)
all_chunks = []

for article in articles:
    chunks = chunk_text(article["content"])
    for chunk in chunks:
        all_chunks.append({"path": article["path"], "text": chunk})

print(f" Loaded {len(all_chunks)} chunks")




model = SentenceTransformer(EMBEDDING_MODEL)

chunk_texts = [c["text"] for c in all_chunks]

import pickle

if os.path.exists("embeddings.pkl"):
    print(" Loading cached embeddings...")
    with open("embeddings.pkl", "rb") as f:
        embeddings = pickle.load(f)
else:
    print("Creating embeddings...")
    embeddings = model.encode(chunk_texts, show_progress_bar=True)
    with open("embeddings.pkl", "wb") as f:
        pickle.dump(embeddings, f)
    print(" Embeddings saved")

embeddings = np.array(embeddings, dtype="float32")



dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
print(" FAISS Index Ready")



def retrieve_docs(query, k=2): 
    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding, dtype="float32")
    D, I = index.search(query_embedding, k)
    return [all_chunks[idx] for idx in I[0]]



def analyze_ticket(ticket_text):
    """
       OPTIMIZED: 
    - Using OpenRouter API (better free tier, no quota issues)
    - Reduced retrieval from k=5 to k=2
    - Shorter context window (200 chars instead of 300)
    - Simplified prompt
    - Timeout handling
    - Better retry logic
    - Rate limiting delay
    """
    
    
    time.sleep(1.5)
    
    docs = retrieve_docs(ticket_text, k=2)
    context = "\n\n".join(d["text"][:200] for d in docs)

    prompt = f"""You are a customer support TRIAGE assistant.

    Analyze the ticket using the provided documentation.

   Ticket:
{ticket_text}

Relevant Documentation:
{context}

Return ONLY valid JSON.

{{
    "status": "replied|escalated",
    "product_area": "Account Access|Billing|Payments|Assessments|Security|General Support",
    "request_type": "bug|feature_request|product_issue|account_issue|billing_issue|security_issue",
    "response": "",
    "justification": ""
}}

Rules:

- Escalate fraud, security issues, account takeover, identity theft, payment disputes, and refund requests.
- Classify the most appropriate product area.
- Generate a professional customer-facing response.

IMPORTANT:
- Never promise refunds.
- Never promise score changes.
- Never promise account restoration.
- Never promise merchant bans.
- Never claim an action has already been taken.
- Never say "we have processed" or "we will process".
- Only explain the documented process and next steps.
- If admin approval is required, tell the user to contact the admin.
- If a refund is requested, say the request can be reviewed.
- If an investigation is needed, say the issue can be escalated for review.

     Return ONLY JSON.
"""

    for attempt in range(MAX_RETRIES):
        try:
            
            response = requests.post(
                url="https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": OPENROUTER_MODEL,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 500
                },
                timeout=API_TIMEOUT
            )
            
            response.raise_for_status()  # Raise error for bad status
            data = response.json()
            
            text = data['choices'][0]['message']['content'].strip()
            
            # Clean markdown
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()
            
            return json.loads(text)
            
        except json.JSONDecodeError as e:
            print(f"  JSON parse error (attempt {attempt + 1}): {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
        except requests.exceptions.Timeout:
            print(f"  Timeout error (attempt {attempt + 1})")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
        except Exception as e:
            error_msg = str(e)[:100]
            print(f"  API error (attempt {attempt + 1}): {error_msg}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)

    # ⚡ Better fallback
    return {
        "status": "replied",
        "product_area": "General Support",
        "request_type": "product_issue",
        "response": "Unable to process. Please resubmit.",
        "justification": "API timeout"
    }


def process_single_ticket(args):
    """Process one ticket - used for parallel execution"""
    idx, row = args
    
    issue = str(row["Issue"]) if pd.notna(row["Issue"]) else ""
    subject = str(row["Subject"]) if pd.notna(row["Subject"]) else ""
    company = str(row["Company"]) if pd.notna(row["Company"]) else ""
    
    combined_text = f"{issue} {subject}"
    
    print(f"  Processing ticket {idx + 1}...", end=" ", flush=True)
    start = time.time()
    
    analysis = analyze_ticket(combined_text)
    
    elapsed = time.time() - start
    print(f"({elapsed:.1f}s)")
    
    return {
        "issue": issue,
        "subject": subject,
        "company": company,
        "status": analysis["status"],
        "product_area": analysis["product_area"],
        "response": analysis["response"],
        "justification": analysis["justification"],
        "request_type": analysis["request_type"]
    }



tickets = pd.read_csv(TICKETS_FILE)

print(f"\n Processing {len(tickets)} tickets...")

results = []
start_time = time.time()

with ThreadPoolExecutor(max_workers=1) as executor:
    futures = {
        executor.submit(process_single_ticket, (idx, row)): idx 
        for idx, row in tickets.iterrows()
    }
    
    for future in as_completed(futures):
        try:
            result = future.result()
            results.append(result)
            
            # ⚡ Save checkpoint every N tickets
            if len(results) % BATCH_CHECKPOINT == 0:
                pd.DataFrame(results).to_csv("checkpoint.csv", index=False)
                print(f" Checkpoint saved ({len(results)} tickets)")
                
        except Exception as e:
            print(f" Error processing ticket: {e}")

elapsed = time.time() - start_time
print(f"\n Completed in {elapsed:.1f}s ({elapsed/len(tickets):.1f}s per ticket)")



output = pd.DataFrame(results)
output.to_csv(OUTPUT_FILE, index=False)
print(f"Output saved to {OUTPUT_FILE}")
print(f" Processed {len(output)} tickets successfully")