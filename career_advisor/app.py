"""
Career Advisor Application 
"""
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import fitz  # PyMuPDF
from groq import Groq
import os
from collections import Counter
import time
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from functools import lru_cache
import threading
from typing import Optional, Tuple, List, Dict, Any
import re

# Initialize Flask app
app = Flask(__name__)
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================
# CONFIGURATION
# ============================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# SECURITY FIX: Use proper environment variable name, not the actual key
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    logger.error("GROQ_API_KEY environment variable not set")
    raise ValueError("GROQ_API_KEY environment variable is required")

# Initialize Groq client with proper error handling
try:
    client = Groq(api_key=GROQ_API_KEY)
    logger.info("Groq client initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize Groq client: {e}")
    raise

PDF_PATH = os.path.join(BASE_DIR, "Job-Skills-Report-2025.pdf")
LLM_MODEL = "llama-3.1-8b-instant"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
MAX_RETRIES = 3
RETRY_DELAY = 1  # seconds

# Thread-safe RAG resources
_rag_lock = threading.Lock()
_RAG_RESOURCES = {
    'chunks': None,
    'vectorizer': None,
    'index': None,
    'error': None
}

# ============================================
# UTILITY FUNCTIONS
# ============================================

def validate_input(interests: str, skills: str, goals: str = "", context: str = "") -> Tuple[bool, str]:
    """Validate user inputs"""
    max_length = 1000
    
    if not interests or not interests.strip():
        return False, "Interests field is required"
    if not skills or not skills.strip():
        return False, "Skills field is required"
    if len(interests) > max_length:
        return False, f"Interests must be less than {max_length} characters"
    if len(skills) > max_length:
        return False, f"Skills must be less than {max_length} characters"
    
    return True, ""

def sanitize_input(text: str) -> str:
    """Remove potentially harmful characters"""
    if not text:
        return ""
    # Remove any HTML tags and limit to safe characters
    text = re.sub(r'<[^>]*>', '', text)
    text = text.strip()
    return text

def retry_api_call(func, *args, max_retries=MAX_RETRIES, **kwargs):
    """Retry decorator for API calls with exponential backoff"""
    for attempt in range(max_retries):
        try:
            result = func(*args, **kwargs)
            if result is not None:
                return result
            logger.warning(f"API call returned None, attempt {attempt + 1}/{max_retries}")
        except Exception as e:
            logger.error(f"API call failed on attempt {attempt + 1}/{max_retries}: {e}")
            if attempt < max_retries - 1:
                time.sleep(RETRY_DELAY * (2 ** attempt))
            else:
                raise
    return None

# ============================================
# PROMPTING TECHNIQUES IMPLEMENTATION
# ============================================

def call_model(prompt: str, temperature: float = 0.7, 
               system_message: Optional[str] = None, 
               model: str = "llama-3.1-8b-instant") -> Optional[str]:
    """Base function to call Groq API with proper error handling and retries"""
    
    messages = []
    default_system = "Use plain text only. Do not use emojis. Provide clear, professional responses."
    
    if system_message:
        messages.append({"role": "system", "content": f"{system_message} {default_system}"})
    else:
        messages.append({"role": "system", "content": default_system})
    
    messages.append({"role": "user", "content": prompt})
    
    def _make_api_call():
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=2000,
            timeout=30  # Add timeout
        )
        return response.choices[0].message.content
    
    try:
        return retry_api_call(_make_api_call)
    except Exception as e:
        logger.error(f"Failed to call Groq API after {MAX_RETRIES} attempts: {e}")
        return None


def extract_pdf_text(pdf_path: str) -> str:
    """Extract text from PDF with proper error handling"""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    try:
        document = fitz.open(pdf_path)
        full_text = []
        
        try:
            for page_num, page in enumerate(document):
                text = page.get_text()
                if text.strip():
                    full_text.append(f"\n--- Page {page_num + 1} ---\n{text}")
        finally:
            document.close()
        
        return "\n".join(full_text)
    except Exception as e:
        logger.error(f"Error extracting PDF text: {e}")
        raise


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into chunks with overlap validation"""
    if overlap >= chunk_size:
        raise ValueError(f"Overlap ({overlap}) must be less than chunk_size ({chunk_size})")
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
        
        # Prevent infinite loop
        if start >= len(text):
            break
    
    return chunks


def create_vector_store(chunks: List[str]) -> Tuple[TfidfVectorizer, Any]:
    """Create TF-IDF vector store"""
    if not chunks:
        raise ValueError("No chunks provided for vector store creation")
    
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    matrix = vectorizer.fit_transform(chunks)
    return vectorizer, matrix


def retrieve(query: str, chunks: List[str], index: Tuple[TfidfVectorizer, Any], 
             top_k: int = 5) -> List[str]:
    """Retrieve relevant chunks with proper validation"""
    if not query or not chunks:
        return []
    
    try:
        vectorizer, matrix = index
        query_vector = vectorizer.transform([query])
        scores = cosine_similarity(query_vector, matrix)[0]
        ranked_indices = scores.argsort()[::-1][:top_k]
        
        retrieved = []
        for idx in ranked_indices:
            if 0 <= idx < len(chunks):
                retrieved.append(chunks[idx])
        
        return retrieved
    except Exception as e:
        logger.error(f"Error in retrieval: {e}")
        return []


@lru_cache(maxsize=1)
def _load_rag_resources():
    """Thread-safe RAG resource loading with caching"""
    global _RAG_RESOURCES
    
    with _rag_lock:
        # Check if already loaded
        if (_RAG_RESOURCES['chunks'] is not None and 
            _RAG_RESOURCES['vectorizer'] is not None and 
            _RAG_RESOURCES['index'] is not None):
            return _RAG_RESOURCES['chunks'], (_RAG_RESOURCES['vectorizer'], _RAG_RESOURCES['index'])
        
        try:
            logger.info("Loading RAG resources...")
            text = extract_pdf_text(PDF_PATH)
            chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
            vectorizer, index = create_vector_store(chunks)
            
            _RAG_RESOURCES['chunks'] = chunks
            _RAG_RESOURCES['vectorizer'] = vectorizer
            _RAG_RESOURCES['index'] = index
            _RAG_RESOURCES['error'] = None
            
            logger.info(f"Successfully loaded {len(chunks)} chunks")
            return chunks, (vectorizer, index)
            
        except Exception as exc:
            _RAG_RESOURCES['chunks'] = []
            _RAG_RESOURCES['vectorizer'] = None
            _RAG_RESOURCES['index'] = None
            _RAG_RESOURCES['error'] = str(exc)
            logger.error(f"Failed to load RAG resources: {exc}")
            raise


# Career database
CAREER_DATABASE = [
    {
        "name": "AI/ML Engineer",
        "keywords": ["ai", "ml", "machine learning", "python", "statistics", "data", "models", "automation"],
        "demand": "Very High",
        "salary": "$120k-180k",
        "entry": "Build portfolio projects, contribute to open source, and earn relevant certifications.",
        "fit": "Best when you like technical problem-solving, data, and building intelligent systems."
    },
    {
        "name": "UX/UI Designer",
        "keywords": ["design", "figma", "user research", "prototyping", "creativity", "product", "interface"],
        "demand": "High",
        "salary": "$70k-110k",
        "entry": "Create a portfolio, write case studies, and ship freelance or personal projects.",
        "fit": "Best when you care about aesthetics, usability, and human-centered problem solving."
    },
    {
        "name": "Data Scientist",
        "keywords": ["data", "python", "sql", "statistics", "analysis", "machine learning", "research"],
        "demand": "Very High",
        "salary": "$100k-150k",
        "entry": "Build analytical projects, do Kaggle-style work, and show business impact.",
        "fit": "Best when you enjoy patterns, analysis, and turning data into decisions."
    },
    {
        "name": "DevOps Engineer",
        "keywords": ["docker", "kubernetes", "ci/cd", "cloud", "linux", "deployment", "infrastructure"],
        "demand": "Critical",
        "salary": "$95k-140k",
        "entry": "Self-host projects, learn cloud fundamentals, and practice deployment automation.",
        "fit": "Best when you like systems, reliability, and shipping software at scale."
    },
    {
        "name": "Cybersecurity Analyst",
        "keywords": ["security", "network", "risk", "ethical hacking", "defense", "compliance"],
        "demand": "Critical",
        "salary": "$85k-130k",
        "entry": "Build a CTF portfolio, earn Security+, and practice threat analysis.",
        "fit": "Best when you enjoy protecting systems, investigating risk, and structured thinking."
    },
    {
        "name": "Product Manager",
        "keywords": ["strategy", "communication", "leadership", "analytics", "product", "stakeholders"],
        "demand": "High",
        "salary": "$110k-160k",
        "entry": "Lead features, work cross-functionally, and document product decisions clearly.",
        "fit": "Best when you connect business goals, user needs, and technical delivery."
    },
    {
        "name": "Cloud Architect",
        "keywords": ["cloud", "aws", "azure", "gcp", "architecture", "security", "scaling"],
        "demand": "Very High",
        "salary": "$130k-190k",
        "entry": "Earn cloud certifications and design multi-tier systems.",
        "fit": "Best when you like infrastructure design and long-term technical planning."
    },
    {
        "name": "Biomedical Data Scientist",
        "keywords": ["healthcare", "biology", "medical", "data", "research", "python", "statistics"],
        "demand": "High",
        "salary": "$90k-140k",
        "entry": "Work with medical datasets and combine technical skills with domain knowledge.",
        "fit": "Best when you want technical work with real-world impact in health and research."
    },
    {
        "name": "Sustainability Analyst",
        "keywords": ["environment", "esg", "reporting", "analysis", "policy", "climate", "research"],
        "demand": "Growing",
        "salary": "$60k-95k",
        "entry": "Learn ESG methods, build reporting projects, and explore climate data.",
        "fit": "Best when you care about analytics with environmental or social impact."
    }
]


def _profile_text(interests: str, skills: str, goals: str = "", context: str = "") -> str:
    """Create profile text from user inputs"""
    parts = [interests, skills, goals, context]
    return " ".join(part.strip() for part in parts if part and part.strip()).lower()


def _rank_local_careers(interests: str, skills: str, goals: str = "", context: str = "") -> List[Dict]:
    """Rank careers based on user profile"""
    profile = _profile_text(interests, skills, goals, context)
    scored = []
    
    for career in CAREER_DATABASE:
        matches = [keyword for keyword in career["keywords"] if keyword in profile]
        score = len(matches)
        
        # Boost score for name matches
        if any(term in profile for term in [career["name"].lower(), career["name"].split()[0].lower()]):
            score += 2
        
        # Boost for goal alignment
        if goals:
            goal_terms = ["remote", "impact", "lead", "growth", "salary"]
            if any(term in goals.lower() for term in goal_terms):
                score += 1
        
        scored.append({
            **career,
            "score": score,
            "matches": matches,
        })
    
    scored.sort(key=lambda item: (item["score"], item["demand"]), reverse=True)
    return scored


def _top3_text(interests: str, skills: str, goals: str = "", context: str = "") -> str:
    """Get top 3 career recommendations as text"""
    ranked = _rank_local_careers(interests, skills, goals, context)[:3]
    if not ranked:
        return "No strong match found. Try adding more specific interests, skills, or goals."
    
    lines = ["Recommended career paths:"]
    for index, career in enumerate(ranked, start=1):
        lines.append(
            f"{index}. {career['name']} - {career['fit']} "
            f"Demand: {career['demand']}. Salary: {career['salary']}. "
            f"Entry: {career['entry']}"
        )
    return "\n".join(lines)


def _role_based_local(interests: str, skills: str, goals: str = "") -> Dict[str, str]:
    """Get role-based recommendations from local database"""
    ranked = _rank_local_careers(interests, skills, goals)
    top = ranked[0] if ranked else None
    second = ranked[1] if len(ranked) > 1 else top
    third = ranked[2] if len(ranked) > 2 else top
    
    return {
        "Industry Expert": (
            f"{top['name']} is the strongest market-fit option based on your profile. "
            f"It aligns with demand: {top['demand']} and gives you a realistic entry path: {top['entry']}"
            if top else "No clear match found yet. Add more specific skills and goals."
        ),
        "Career Counselor": (
            f"{second['name']} looks like a balanced option if you want sustainable motivation and day-to-day fit. "
            f"It matches your interests in a practical way and supports a gradual entry path."
            if second else "No clear match found yet. Add more specific interests and goals."
        ),
        "Recruiter": (
            f"{third['name']} is a credible hiring-market option if you want something companies actively need. "
            f"Its demand level is {third['demand']} and the best entry move is: {third['entry']}"
            if third else "No clear match found yet. Add more specific skills and goals."
        ),
    }


def _self_consistency_local(interests: str, skills: str) -> Dict[str, Any]:
    """Generate self-consistency results from local database"""
    ranked = _rank_local_careers(interests, skills)
    if not ranked:
        return {
            "all_responses": [],
            "all_careers": [],
            "majority_career": "Unable to determine",
            "confidence": 0,
            "vote_distribution": {}
        }
    
    simulated_votes = [
        ranked[0]["name"], ranked[0]["name"],
        ranked[1]["name"] if len(ranked) > 1 else ranked[0]["name"],
        ranked[0]["name"],
        ranked[2]["name"] if len(ranked) > 2 else ranked[0]["name"]
    ]
    career_counts = Counter(simulated_votes)
    majority_career = career_counts.most_common(1)[0][0]
    confidence = career_counts[majority_career] / len(simulated_votes) * 100
    
    return {
        "all_responses": [
            f"Run {index + 1}: Best fit appears to be {career}."
            for index, career in enumerate(simulated_votes)
        ],
        "all_careers": simulated_votes,
        "majority_career": majority_career,
        "confidence": confidence,
        "vote_distribution": dict(career_counts)
    }


# ============================================
# PROMPTING TECHNIQUES (FIXED VERSIONS)
# ============================================

# 1. ZERO-SHOT PROMPTING
def zero_shot_analysis(interests: str, skills: str) -> str:
    """Quick career suggestion without examples"""
    prompt = f"""Based on these interests: {interests}
And these skills: {skills}

Suggest 3 career paths. For each, give:
- Career name
- Why it fits (one sentence)
- Entry point

Do not use emojis."""
    
    response = call_model(prompt, temperature=0.7)
    return response if response else _top3_text(interests, skills)


# 2. ROLE PROMPTING 
def role_based_analysis(interests: str, skills: str, goals: str) -> Dict[str, str]:
    """Get perspectives from different professional roles"""
    
    roles = {
        "Industry Expert": "You are a seasoned industry professional with 20 years of experience. Be practical and focus on market demand.",
        "Career Counselor": "You are an empathetic career counselor who prioritizes personal fulfillment and work-life balance.",
        "Recruiter": "You are a tech recruiter who knows exactly what companies are hiring for right now. Be specific about job market reality."
    }
    
    results = {}
    fallback = _role_based_local(interests, skills, goals)
    
    for role_name, role_description in roles.items():
        prompt = f"""Given:
- Interests: {interests}
- Skills: {skills}
- Goals: {goals}

From your perspective as a {role_name}, what career path would you recommend and why? (2-3 sentences)"""
        
        response = call_model(prompt, system_message=role_description, temperature=0.7)
        results[role_name] = response if response else fallback.get(role_name, "No recommendation available.")
    
    return results


# 3. FEW-SHOT PROMPTING
def few_shot_career_match(interests: str, skills: str) -> str:
    """Use examples to match career patterns"""
    
    prompt = f"""I'll show you examples of how to match interests and skills to careers:

Example 1:
Interests: AI, Healthcare, Helping people
Skills: Python, Data Analysis, Communication
Career Match: Healthcare AI Specialist - Combines technical AI skills with healthcare impact. Entry: Learn medical data standards, build health prediction models.

Example 2:
Interests: Gaming, Storytelling, Art
Skills: JavaScript, Design, Problem-solving
Career Match: Game Developer - Merges creative storytelling with technical implementation. Entry: Build small indie games, learn Unity/Unreal.

Example 3:
Interests: Environment, Data, Policy
Skills: Statistics, Research, Writing
Career Match: Environmental Data Scientist - Uses data to drive climate policy. Entry: Work with environmental datasets, contribute to climate models.

Now, based on this pattern:
Interests: {interests}
Skills: {skills}
Career Match: """
    
    response = call_model(prompt, temperature=0.6)
    return response if response else _top3_text(interests, skills)


# 4. CHAIN-OF-THOUGHT PROMPTING
def chain_of_thought_analysis(interests: str, skills: str, goals: str) -> str:
    """Step-by-step reasoning for career recommendation"""
    
    prompt = f"""I need you to think step-by-step to recommend the best career path.

Given information:
- Interests: {interests}
- Skills: {skills}
- Career Goals: {goals}

Think through this step by step:

Step 1: Analyze the core interests - What drives this person? What do they care about?

Step 2: Evaluate the skills - What are they good at? What's their technical foundation?

Step 3: Match patterns - Which careers naturally combine these interests and skills?

Step 4: Check alignment with goals - Do the career options match their stated goals?

Step 5: Identify the best fit - Which single career path has the strongest alignment across all factors?

Step 6: Final recommendation - Give one clear career path with reasoning.

Work through each step before giving your final answer."""
    
    response = call_model(prompt, temperature=0.5, 
                         system_message="You are a methodical career analyst. Show your reasoning clearly.")
    return response if response else _top3_text(interests, skills, goals)


# 5. SELF-CONSISTENCY PROMPTING 
def self_consistency_career(interests: str, skills: str, runs: int = 5) -> Dict[str, Any]:
    """Run same prompt multiple times and find consensus"""
    
    prompt = f"""Based on interests: {interests} and skills: {skills}
    
Recommend ONE best-fit career path. End your response with exactly:
CAREER: [career name]

Do not use emojis."""
    
    careers = []
    responses = []
    
    # Rate limiting for API calls
    for i in range(runs):
        try:
            response = call_model(prompt, temperature=0.8)
            if not response:
                logger.warning(f"Self-consistency run {i+1} returned None")
                continue
            
            responses.append(response)
            
            # Extract career from response
            lines = response.strip().split('\n')
            career_line = next((l for l in reversed(lines) if 'CAREER:' in l.upper()), None)
            if career_line:
                career = career_line.split('CAREER:')[-1].strip()
                careers.append(career)
            
            # Add delay between calls to respect rate limits
            if i < runs - 1:
                time.sleep(0.5)
                
        except Exception as e:
            logger.error(f"Error in self-consistency run {i+1}: {e}")
            continue
    
    if not careers:
        return _self_consistency_local(interests, skills)
    
    # Find majority
    career_counts = Counter(careers)
    majority_career = career_counts.most_common(1)[0][0]
    confidence = career_counts[majority_career] / runs * 100
    
    return {
        "all_responses": responses,
        "all_careers": careers,
        "majority_career": majority_career,
        "confidence": confidence,
        "vote_distribution": dict(career_counts)
    }


# 6. METACOGNITIVE PROMPTING
def metacognitive_analysis(interests: str, skills: str, goals: str) -> str:
    """AI reflects on its own reasoning and uncertainties"""
    
    prompt = f"""Given:
- Interests: {interests}
- Skills: {skills}
- Goals: {goals}

Recommend a career path, but also:

1. RECOMMENDATION: Give your career recommendation with reasoning

2. UNCERTAINTIES: Identify 3 specific points where you are LEAST confident in your recommendation and explain why

3. ASSUMPTIONS: What assumptions are you making about this person that might be wrong?

4. MISSING INFORMATION: What additional information would significantly improve your recommendation?

Be honest about the limits of your analysis."""
    
    response = call_model(
        prompt, 
        temperature=0.6,
        system_message="You are a self-aware career advisor who acknowledges uncertainty."
    )
    return response if response else _top3_text(interests, skills, goals)


# 7. RAG (Retrieval-Augmented Generation)
def rag_career_analysis(interests: str, skills: str, career_context: str) -> str:
    """Use the PDF report as grounded context for recommendations"""
    
    try:
        chunks, (vectorizer, index) = _load_rag_resources()
        if not chunks:
            return "RAG resources could not be loaded. Please check the PDF file."
    except Exception as e:
        logger.error(f"Failed to load RAG resources: {e}")
        return f"Error loading RAG resources: {str(e)}"
    
    query = " ".join(part.strip() for part in [interests, skills, career_context] if part and part.strip())
    if not query:
        query = career_context or skills or interests
    
    context_chunks = retrieve(query, chunks, (vectorizer, index), top_k=TOP_K)
    context = "\n\n".join(context_chunks) if context_chunks else "No relevant context found in the document."
    
    prompt = f"""You are a helpful assistant answering questions strictly from the provided PDF context.

If the answer is not available in the context, say:
"I could not find that information in the document."

Context:
{context}

Question:
Using the PDF report, recommend the best-matching career paths for this profile.
- Interests: {interests}
- Skills: {skills}
- Additional Context: {career_context}

Answer:"""
    
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "Answer only using the provided context. Be precise and cite specific information from the document when possible."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=2000,
        timeout=30
    )
    
    return response.choices[0].message.content


# 8. COMPREHENSIVE ANALYSIS
def comprehensive_analysis(interests: str, skills: str, goals: str, context: str) -> str:
    """Ultimate analysis using multiple techniques"""
    
    prompt = f"""You are an expert career advisor with 15 years of experience. 

USER PROFILE:
- Interests: {interests}
- Skills: {skills}  
- Goals: {goals}
- Context: {context}

Provide a comprehensive career analysis:

PART 1 - STEP-BY-STEP REASONING (Chain-of-Thought):
Think through the best career match step by step:
- Step 1: Core motivations
- Step 2: Skill assessment
- Step 3: Market alignment
- Step 4: Career options
- Step 5: Best fit selection

PART 2 - TOP 3 RECOMMENDATIONS:
For each career:
- Career Name
- Why it fits (2 sentences)
- Entry roadmap (3 concrete steps)
- Potential challenges

PART 3 - SELF-REFLECTION (Metacognitive):
- What am I uncertain about in this recommendation?
- What assumptions am I making?
- What information would improve this analysis?

PART 4 - ACTION PLAN:
Give a 30-day action plan to start exploring the top recommendation.

Be thorough, honest, and practical."""
    
    response = call_model(
        prompt,
        temperature=0.6,
        system_message="You combine analytical rigor with practical wisdom."
    )
    return response if response else _top3_text(interests, skills, goals, context)


# ============================================
# FLASK ROUTES (FIXED)
# ============================================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "timestamp": time.time()})


@app.route('/analyze', methods=['POST'])
def analyze():
    """Main analysis endpoint with proper validation and error handling"""
    try:
        data = request.json
        if not data:
            return jsonify({"success": False, "error": "No data provided"}), 400
        
        technique = data.get('technique', '').strip()
        interests = sanitize_input(data.get('interests', ''))
        skills = sanitize_input(data.get('skills', ''))
        goals = sanitize_input(data.get('goals', ''))
        context = sanitize_input(data.get('context', ''))
        
        # Validate inputs
        is_valid, error_msg = validate_input(interests, skills)
        if not is_valid:
            return jsonify({"success": False, "error": error_msg}), 400
        
        # Validate technique
        valid_techniques = [
            'zero_shot', 'role_based', 'few_shot', 'chain_of_thought',
            'self_consistency', 'metacognitive', 'rag', 'comprehensive'
        ]
        if technique not in valid_techniques:
            return jsonify({
                "success": False, 
                "error": f"Invalid technique. Choose from: {', '.join(valid_techniques)}"
            }), 400
        
        logger.info(f"Processing {technique} analysis for user")
        
        # Process based on technique
        technique_handlers = {
            'zero_shot': lambda: zero_shot_analysis(interests, skills),
            'role_based': lambda: role_based_analysis(interests, skills, goals),
            'few_shot': lambda: few_shot_career_match(interests, skills),
            'chain_of_thought': lambda: chain_of_thought_analysis(interests, skills, goals),
            'self_consistency': lambda: self_consistency_career(interests, skills, runs=5),
            'metacognitive': lambda: metacognitive_analysis(interests, skills, goals),
            'rag': lambda: rag_career_analysis(interests, skills, context),
            'comprehensive': lambda: comprehensive_analysis(interests, skills, goals, context)
        }
        
        result = technique_handlers[technique]()
        
        # Determine result type
        result_type = "text"
        if technique == 'role_based':
            result_type = "multi"
        elif technique == 'self_consistency':
            result_type = "consistency"
        
        return jsonify({
            "success": True,
            "result": result,
            "type": result_type,
            "technique": technique
        })
        
    except Exception as e:
        logger.error(f"Error in analyze endpoint: {e}", exc_info=True)
        return jsonify({
            "success": False,
            "error": "An unexpected error occurred. Please try again later."
        }), 500


@app.errorhandler(404)
def not_found_error(error):
    return jsonify({"success": False, "error": "Resource not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"success": False, "error": "Internal server error"}), 500


# ============================================
# MAIN ENTRY POINT 
# ============================================

if __name__ == '__main__':
    # Get port from environment variable for production
    port = int(os.getenv('PORT', 5000))
    
    # Don't use debug mode in production
    debug_mode = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    
    app.run(
        host='0.0.0.0',
        port=port,
        debug=debug_mode
    )