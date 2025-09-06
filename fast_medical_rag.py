#!/usr/bin/env python3
"""
Fast Medical RAG using TF-IDF embeddings
"""

import json
import faiss
import pickle
import requests
import time
import logging
import numpy as np
from pathlib import Path
from sklearn.preprocessing import normalize
from typing import List, Dict
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    score: float
    metadata: Dict

class FastMedicalRAG:
    def __init__(self, 
                 rag_dir: str = "medical_rag",
                 ollama_url: str = "http://localhost:11434",
                 ollama_model: str = "llama3:latest"):
        
        logger.info("�� Loading Fast Medical RAG...")
        
        self.rag_dir = Path(rag_dir)
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        
        # Load all components
        self.load_components()
        self.verify_ollama()
        
        logger.info("✅ Fast Medical RAG ready!")
    
    def load_components(self):
        """Load medical chunks, index, and vectorizer"""
        logger.info("📖 Loading medical components...")
        
        # Load chunks
        with open(self.rag_dir / "medical_chunks.json", 'r') as f:
            self.chunks = json.load(f)
        
        # Load FAISS index
        self.index = faiss.read_index(str(self.rag_dir / "medical_index.faiss"))
        
        # Load lookup
        with open(self.rag_dir / "chunk_lookup.pkl", 'rb') as f:
            self.lookup = pickle.load(f)
        
        # Load vectorizer
        with open(self.rag_dir / "vectorizer.pkl", 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        logger.info(f"✅ Loaded {len(self.chunks):,} chunks, {self.index.ntotal:,} vectors")
    
    def verify_ollama(self):
        """Check Ollama"""
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            self.ollama_available = response.status_code == 200
        except:
            self.ollama_available = False
        
        logger.info(f"🤖 Ollama: {'✅' if self.ollama_available else '❌'}")
    
    def encode_query(self, query: str) -> np.ndarray:
        """Encode query using same TF-IDF vectorizer"""
        # Simple medical expansion
        expanded = query
        if 'mi' in query.lower() and 'myocardial' not in query.lower():
            expanded += " myocardial infarction heart attack"
        elif 'chf' in query.lower():
            expanded += " congestive heart failure cardiac"
        
        # Transform with same vectorizer
        query_vector = self.vectorizer.transform([expanded]).toarray().astype(np.float32)
        
        # L2 normalize (same as training)
        query_normalized = normalize(query_vector, norm='l2')
        
        return query_normalized
    
    def retrieve_documents(self, query: str, k: int = 5) -> List[RetrievalResult]:
        """Fast retrieval using TF-IDF similarity"""
        
        # Encode query
        query_vector = self.encode_query(query)
        
        # Search FAISS (cosine similarity with normalized vectors)
        scores, indices = self.index.search(query_vector, k)
        
        # Get results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            
            chunk = self.chunks[idx]
            result = RetrievalResult(
                chunk_id=f"chunk_{idx}",
                text=chunk.get('text', '')[:800],
                score=float(score),
                metadata=chunk.get('metadata', {})
            )
            results.append(result)
        
        return results
    
    def build_prompt(self, query: str, docs: List[RetrievalResult]) -> str:
        """Build medical prompt"""
        if not docs:
            return f"No medical records found for: {query}"
        
        context = "\n\n".join([
            f"Medical Record {i+1}: {doc.text[:500]}"
            for i, doc in enumerate(docs[:4])
        ])
        
        return f"""Answer based on these medical records from MIMIC-IV:

{context}

Question: {query}
Answer:"""
    
    def generate_response(self, query: str, docs: List[RetrievalResult]) -> str:
        """Generate medical response"""
        
        if not self.ollama_available:
            return "❌ Ollama not available"
        
        if not docs:
            return "No relevant medical records found."
        
        prompt = self.build_prompt(query, docs)
        
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 400,
                    }
                },
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json().get('response', 'No response')
            else:
                return f"❌ Error: {response.status_code}"
                
        except Exception as e:
            return f"❌ Error: {str(e)}"
    
    def ask(self, query: str) -> Dict:
        """Fast medical RAG pipeline"""
        start_time = time.time()
        
        try:
            # Fast retrieval
            docs = self.retrieve_documents(query, k=5)
            
            # Generate response
            answer = self.generate_response(query, docs)
            
            return {
                "query": query,
                "answer": answer,
                "sources": len(docs),
                "time": round(time.time() - start_time, 2),
                "embedding_type": "TF-IDF"
            }
            
        except Exception as e:
            return {
                "query": query,
                "answer": f"Error: {str(e)}",
                "sources": 0,
                "time": round(time.time() - start_time, 2),
                "embedding_type": "TF-IDF"
            }
    
    def run_evaluation(self, max_questions: int = 32) -> Dict:
        """Run fast evaluation"""
        
        logger.info(f"🧪 Starting evaluation ({max_questions} questions)...")
        
        questions = [
            "What are the demographics of patients with heart failure?",
            "Which patient populations have the highest readmission rates?",
            "What are the most common ICD-9 codes for cardiovascular conditions?",
            "What are the presenting symptoms for patients with acute MI?",
            "What medications are commonly prescribed for heart failure patients?",
            "What surgical procedures are performed for cardiac patients?",
            "What are the factors associated with ICU mortality?",
            "What laboratory abnormalities are seen in septic patients?",
            "What is the average length of stay for different diagnoses?",
            "Which patients required mechanical ventilation and why?",
            "How do patients with COPD typically present to the hospital?",
            "What antibiotics are used for pneumonia treatment?",
            "What are the predictors of prolonged hospital stay?",
            "How do cardiac biomarkers correlate with patient outcomes?",
            "What are the patterns of ICU bed utilization?",
            "Which patients developed hospital-acquired infections?",
            "What are common comorbidities in elderly ICU patients?",
            "Which patients have both diabetes and hypertension diagnoses?",
            "What are the chief complaints for emergency department visits?",
            "What medication allergies are most frequently documented?",
            "What are the indications for central line placement?",
            "How do complication rates vary by medical service?",
            "What imaging findings are documented for stroke patients?",
            "Which medical services have the highest patient volumes?",
            "How do patients get readmitted within 30 days?",
            "Describe the clinical course of patients with pneumonia",
            "How are diabetic patients managed during hospitalization?",
            "Describe the use of dialysis in ICU patients",
            "Which patients have abnormal kidney function tests?",
            "What diagnosis codes are associated with ICU admissions?",
            "Find patients with sepsis diagnosis codes and their outcomes",
            "How does patient sex correlate with specific medical services?"
        ]
        
        questions = questions[:max_questions]
        
        results = []
        successful = 0
        total_start = time.time()
        
        for i, question in enumerate(questions, 1):
            logger.info(f"📝 Question {i}/{len(questions)}: {question[:50]}...")
            
            try:
                result = self.ask(question)
                results.append(result)
                
                if "Error:" not in result['answer']:
                    successful += 1
                    logger.info(f"   ✅ {result['time']:.1f}s - {result['sources']} sources")
                else:
                    logger.error(f"   ❌ Error")
                
            except Exception as e:
                logger.error(f"   ❌ System error: {e}")
        
        total_time = time.time() - total_start
        
        summary = {
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "total_questions": len(questions),
            "successful": successful,
            "success_rate": round(successful / len(questions) * 100, 1),
            "total_time": round(total_time, 1),
            "avg_time": round(total_time / len(questions), 1),
            "embedding_type": "TF-IDF",
            "medical_chunks": len(self.chunks),
            "results": results
        }
        
        # Save results
        with open("fast_medical_evaluation.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Print summary
        logger.info("=" * 50)
        logger.info("🎉 FAST MEDICAL EVALUATION COMPLETE!")
        logger.info("=" * 50)
        logger.info(f"📊 Questions: {len(questions)}")
        logger.info(f"✅ Success Rate: {summary['success_rate']}%")
        logger.info(f"⚡ Avg Time: {summary['avg_time']}s")
        logger.info(f"🧬 Embedding: {summary['embedding_type']}")
        logger.info(f"📖 Medical Chunks: {summary['medical_chunks']:,}")
        
        return summary

def main():
    import sys
    
    max_questions = 32
    
    for arg in sys.argv:
        if arg.startswith("--max-questions="):
            max_questions = int(arg.split("=")[1])
    
    try:
        rag = FastMedicalRAG()
        
        print(f"\n🎉 Fast Medical RAG Ready!")
        print(f"📊 Medical chunks: {len(rag.chunks):,}")
        print(f"🔍 FAISS vectors: {rag.index.ntotal:,}")
        print(f"🧬 Embedding: TF-IDF (512D)")
        
        print(f"\n🧪 Running evaluation ({max_questions} questions)...")
        rag.run_evaluation(max_questions=max_questions)
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
