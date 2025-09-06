#!/usr/bin/env python3
"""
Streaming-First Medical RAG System
Prioritizes streaming with smart caching, avoids memory issues
"""

import os
import json
import faiss
import numpy as np
import pickle
import requests
import time
import logging
import ijson
import subprocess
import gc
import psutil
from pathlib import Path
from typing import List, Dict, Optional, Set
from dataclasses import dataclass
from collections import OrderedDict

# GPU Setup
def setup_gpu():
    """Simple GPU setup"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True, timeout=5)
        
        if result.returncode == 0:
            gpu_memory = {}
            for line in result.stdout.strip().split('\n'):
                parts = line.split(', ')
                if len(parts) == 2:
                    gpu_id, free_memory = parts
                    gpu_memory[int(gpu_id)] = int(free_memory)
            
            best_gpu, best_memory = max(gpu_memory.items(), key=lambda x: x[1])
            if best_memory > 1500:
                if 'CUDA_VISIBLE_DEVICES' not in os.environ:
                    os.environ['CUDA_VISIBLE_DEVICES'] = str(best_gpu)
                return "cuda:0", best_memory
        
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        return "cpu", 0
    except:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        return "cpu", 0

SELECTED_DEVICE, GPU_MEMORY = setup_gpu()

try:
    import torch
    from sentence_transformers import SentenceTransformer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("❌ sentence-transformers not available")

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    score: float
    metadata: Dict

class StreamingMedicalRAGSystem:
    """Streaming-First Medical RAG System - no preloading, just smart caching"""
    
    def __init__(self, 
                 index_path: str = "medical_rag_index/medical_index.faiss",
                 lookup_path: str = "medical_rag_index/chunk_lookup.pkl",
                 chunks_path: str = "fullmetaopp_clinical_chunks.json",
                 embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
                 ollama_url: str = "http://localhost:11434",
                 ollama_model: str = "llama3:latest"):
        
        logger.info("🚀 Initializing Streaming Medical RAG System...")
        
        self.index_path = Path(index_path)
        self.lookup_path = Path(lookup_path) 
        self.chunks_path = Path(chunks_path)
        self.embedding_model = embedding_model
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        
        # Medical terms (essential only)
        self.medical_terms = {
            'patient', 'diagnosis', 'treatment', 'medication', 'symptoms',
            'heart', 'lung', 'cardiac', 'diabetes', 'hypertension',
            'pneumonia', 'sepsis', 'surgery', 'admission', 'discharge'
        }
        
        # Smart LRU cache using OrderedDict for O(1) operations
        self.chunk_cache = OrderedDict()
        self.max_cache_size = 2000  # Increased since we're not preloading
        
        # Performance tracking
        self.cache_hits = 0
        self.cache_misses = 0
        self.streaming_reads = 0
        self.total_chunks_accessed = 0
        
        # Load components
        self.load_faiss_index()
        self.setup_embedding_model()
        self.verify_ollama()
        
        # Get file info
        file_size_gb = self.chunks_path.stat().st_size / (1024**3)
        logger.info(f"📁 Chunks file: {file_size_gb:.1f} GB")
        logger.info("🎯 Strategy: STREAMING (no preloading)")
        
        logger.info("✅ Streaming Medical RAG System ready!")
    
    def load_faiss_index(self):
        """Load FAISS index efficiently"""
        logger.info("📊 Loading FAISS index...")
        
        self.index = faiss.read_index(str(self.index_path))
        
        with open(self.lookup_path, 'rb') as f:
            self.chunk_lookup = pickle.load(f)
        
        # Optimize for speed over accuracy
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = 8  # Faster search
        
        logger.info(f"✅ FAISS loaded: {self.index.ntotal:,} vectors")

    def setup_embedding_model(self):
        """Setup embedding model"""
        logger.info("🧠 Setting up embedding model...")
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers required")
        
        device = SELECTED_DEVICE if torch.cuda.is_available() and "cuda" in SELECTED_DEVICE else "cpu"
        
        self.model = SentenceTransformer(self.embedding_model, device=device)
        self.model_device = device
        
        # Test encoding
        test_embedding = self.encode_query("test")
        if test_embedding.shape[1] != self.index.d:
            raise ValueError(f"Dimension mismatch: {test_embedding.shape[1]} != {self.index.d}")
        
        logger.info(f"✅ Model ready on {device}")
            
    def verify_ollama(self):
        """Verify Ollama"""
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = [m.get('name', '') for m in response.json().get('models', [])]
                self.ollama_available = self.ollama_model in models
            else:
                self.ollama_available = False
        except:
            self.ollama_available = False
        
        logger.info(f"🤖 Ollama: {'✅' if self.ollama_available else '❌'}")
    
    def encode_query(self, query: str) -> np.ndarray:
        """Encode query with minimal processing"""
        # Simple abbreviation expansion
        query_lower = query.lower()
        if 'mi' in query_lower:
            query = query + ' myocardial infarction'
        elif 'chf' in query_lower:
            query = query + ' heart failure'
        elif 'copd' in query_lower:
            query = query + ' pulmonary disease'
        
        embedding = self.model.encode(
            query.strip(),
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=1
        )
        
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)
        
        embedding = embedding.astype(np.float32)
        faiss.normalize_L2(embedding)
        
        return embedding
    
    def get_chunk_by_id_fast(self, chunk_id: str) -> Optional[Dict]:
        """Fast streaming chunk retrieval with smart LRU cache"""
        
        # Check cache first (O(1) with OrderedDict)
        if chunk_id in self.chunk_cache:
            self.cache_hits += 1
            # Move to end (most recently used)
            chunk_data = self.chunk_cache.pop(chunk_id)
            self.chunk_cache[chunk_id] = chunk_data
            return chunk_data
        
        # Cache miss - need to stream
        self.cache_misses += 1
        self.streaming_reads += 1
        self.total_chunks_accessed += 1
        
        try:
            chunk_index = int(chunk_id.replace('chunk_', ''))
        except:
            return None
        
        # Optimized streaming with early termination
        current_index = 0
        chunk_data = None
        
        try:
            with open(self.chunks_path, 'rb') as f:
                parser = ijson.items(f, 'item')
                
                for chunk in parser:
                    if current_index == chunk_index:
                        if isinstance(chunk, dict):
                            chunk_data = chunk.copy()
                            chunk_data['id'] = chunk_id
                            break
                    
                    current_index += 1
                    
                    # Early termination - don't read too far
                    if current_index > chunk_index + 20:
                        break
            
            # Add to cache if found
            if chunk_data:
                # Remove oldest if cache is full
                if len(self.chunk_cache) >= self.max_cache_size:
                    self.chunk_cache.popitem(last=False)  # Remove oldest
                
                self.chunk_cache[chunk_id] = chunk_data
            
            return chunk_data
            
        except Exception as e:
            logger.warning(f"Error reading chunk {chunk_id}: {e}")
            return None
    
    def is_medical_relevant(self, text: str) -> bool:
        """Fast medical relevance check"""
        if len(text) < 25:
            return False
        
        text_lower = text.lower()
        # Quick check - at least one medical term
        return any(term in text_lower for term in self.medical_terms)
    
    def retrieve_documents(self, query: str, k: int = 5) -> List[RetrievalResult]:
        """Fast document retrieval with minimal overhead"""
        
        # Conservative search to minimize I/O
        search_k = min(k + 3, 10)
        
        # Encode and search
        query_embedding = self.encode_query(query)
        distances, indices = self.index.search(query_embedding, search_k)
        
        # Process results efficiently
        results = []
        processed = 0
        
        for distance, idx in zip(distances[0], indices[0]):
            if idx == -1 or processed >= k:
                continue
                
            chunk_id = self.chunk_lookup.get(idx, f"unknown_{idx}")
            chunk_data = self.get_chunk_by_id_fast(chunk_id)
            
            if chunk_data:
                text = chunk_data.get('text', '')
                
                # Quick relevance check
                if self.is_medical_relevant(text):
                    result = RetrievalResult(
                        chunk_id=chunk_id,
                        text=text[:800],  # Truncate for speed
                        score=float(distance),
                        metadata=chunk_data.get('metadata', {})
                    )
                    results.append(result)
                    processed += 1
        
        return results
    
    def build_prompt(self, query: str, context_docs: List[RetrievalResult]) -> str:
        """Build efficient prompt"""
        if not context_docs:
            return f"Question: {query}\nAnswer: No relevant clinical data found."
        
        context_parts = []
        for i, doc in enumerate(context_docs[:3]):  # Limit to 3 for speed
            text = doc.text.strip()
            if len(text) > 500:  # Shorter for faster processing
                text = text[:500] + "..."
            context_parts.append(f"Record {i+1}: {text}")
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""Medical AI: Answer based on clinical records.

Records:
{context}

Question: {query}

Answer:"""
        
        return prompt
    
    def generate_response(self, query: str, context_docs: List[RetrievalResult]) -> str:
        """Generate response with optimized settings"""
        
        if not self.ollama_available:
            return "❌ Ollama not available"
        
        if not context_docs:
            return "No relevant clinical records found."
        
        prompt = self.build_prompt(query, context_docs)
        
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "top_p": 0.9,
                        "num_predict": 300,  # Shorter for speed
                    }
                },
                timeout=45  # Shorter timeout
            )
            
            if response.status_code == 200:
                return response.json().get('response', 'No response')
            else:
                return f"❌ Generation error: {response.status_code}"
                
        except Exception as e:
            return f"❌ Error: {str(e)}"
    
    def ask(self, query: str, k: int = 5) -> Dict:
        """Streaming RAG pipeline"""
        start_time = time.time()
        
        try:
            # Retrieve documents
            retrieved_docs = self.retrieve_documents(query, k=k)
            
            if not retrieved_docs:
                return {
                    "query": query,
                    "answer": "No relevant clinical records found.",
                    "sources": 0,
                    "time": round(time.time() - start_time, 2),
                    "cache_size": len(self.chunk_cache),
                    "error": None
                }
            
            # Generate response
            answer = self.generate_response(query, retrieved_docs)
            
            total_time = time.time() - start_time
            
            return {
                "query": query,
                "answer": answer,
                "sources": len(retrieved_docs),
                "time": round(total_time, 2),
                "cache_size": len(self.chunk_cache),
                "error": None
            }
            
        except Exception as e:
            return {
                "query": query,
                "answer": f"Error: {str(e)}",
                "sources": 0,
                "time": round(time.time() - start_time, 2),
                "cache_size": len(self.chunk_cache),
                "error": str(e)
            }

    def get_performance_stats(self) -> Dict:
        """Get comprehensive performance statistics"""
        total_accesses = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / max(1, total_accesses)) * 100
        
        return {
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "streaming_reads": self.streaming_reads,
            "hit_rate_percent": round(hit_rate, 1),
            "cache_size": len(self.chunk_cache),
            "max_cache_size": self.max_cache_size,
            "total_chunks_accessed": self.total_chunks_accessed
        }

    def run_evaluation(self, max_questions: int = 20) -> Dict:
        """Fast streaming evaluation"""
        
        logger.info(f"🧪 Starting streaming evaluation ({max_questions} questions)...")
        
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
            "What medication allergies are most frequently documented?"
        ]
        
        questions = questions[:max_questions]
        
        results = []
        successful = 0
        failed = 0
        total_start = time.time()
        
        for i, question in enumerate(questions, 1):
            logger.info(f"📝 Question {i}/{len(questions)}: {question[:50]}...")
            
            try:
                result = self.ask(question, k=5)
                
                if result.get('error'):
                    failed += 1
                    logger.error(f"   ❌ Error: {result['error']}")
                else:
                    successful += 1
                    logger.info(f"   ✅ Success ({result['time']:.1f}s) - {result['sources']} sources, "
                               f"cache: {result['cache_size']}")
                
                results.append(result)
                
            except Exception as e:
                failed += 1
                error_result = {
                    "query": question,
                    "answer": f"System error: {str(e)}",
                    "sources": 0,
                    "time": 0,
                    "cache_size": len(self.chunk_cache),
                    "error": str(e)
                }
                results.append(error_result)
                logger.error(f"   ❌ System error: {e}")
            
            # Light cleanup every 5 questions
            if i % 5 == 0:
                gc.collect()
        
        total_time = time.time() - total_start
        
        # Get performance stats
        perf_stats = self.get_performance_stats()
        
        # Get file info
        try:
            file_size_gb = self.chunks_path.stat().st_size / (1024**3)
        except:
            file_size_gb = 0
        
        summary = {
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "total_questions": len(questions),
            "successful": successful,
            "failed": failed,
            "success_rate": round(successful / len(questions) * 100, 1),
            "total_time": round(total_time, 1),
            "avg_time": round(total_time / len(questions), 1),
            "performance_stats": {
                **perf_stats,
                "file_size_gb": round(file_size_gb, 1),
                "strategy": "streaming"
            },
            "system_info": {
                "index_vectors": self.index.ntotal,
                "ollama_available": self.ollama_available,
                "device": getattr(self, 'model_device', 'unknown')
            },
            "results": results
        }
        
        # Save results
        output_file = "streaming_evaluation_results.json"
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Print comprehensive summary
        logger.info("=" * 60)
        logger.info("🎉 STREAMING EVALUATION COMPLETE!")
        logger.info("=" * 60)
        logger.info(f"📊 Questions: {len(questions)}")
        logger.info(f"✅ Success Rate: {summary['success_rate']}%")
        logger.info(f"⏱️ Total Time: {summary['total_time']}s")
        logger.info(f"⚡ Avg Time: {summary['avg_time']}s")
        logger.info(f"🎮 Device: {summary['system_info']['device']}")
        logger.info(f"💾 Cache: {perf_stats['cache_size']}/{perf_stats['max_cache_size']}")
        logger.info(f"📈 Hit Rate: {perf_stats['hit_rate_percent']}%")
        logger.info(f"📖 Streaming Reads: {perf_stats['streaming_reads']}")
        logger.info(f"📁 File Size: {summary['performance_stats']['file_size_gb']} GB")
        logger.info(f"📁 Results saved: {output_file}")
        
        return summary


def main():
    """Streaming main function"""
    import sys
    
    max_questions = 32  # Back to original default
    
    for arg in sys.argv:
        if arg.startswith("--max-questions="):
            max_questions = int(arg.split("=")[1])
    
    try:
        # Initialize streaming system (no preloading!)
        rag = StreamingMedicalRAGSystem()
        
        print(f"\n🎉 Streaming Medical RAG System Ready!")
        print(f"📊 FAISS: {rag.index.ntotal:,} vectors")
        print(f"🤖 Ollama: {'✅' if rag.ollama_available else '❌'}")
        print(f"🎮 Device: {getattr(rag, 'model_device', 'unknown')}")
        print(f"🎯 Strategy: STREAMING")
        print(f"💾 LRU Cache: {rag.max_cache_size} chunks max")
        
        # Quick test
        print(f"\n🧪 Running streaming evaluation ({max_questions} questions)...")
        rag.run_evaluation(max_questions=max_questions)
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)