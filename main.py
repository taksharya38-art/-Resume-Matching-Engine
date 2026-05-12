import math

SKILL_ALIASES = {
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",
    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",
    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",
    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",
    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",
    "android": "android",
    "firebase": "firebase",
    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}

resumes = [
    {"id": "01", "name": "Arjun Sharma",    "skills": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"},
    {"id": "02", "name": "Priya Nair",      "skills": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"id": "03", "name": "Rahul Gupta",     "skills": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"},
    {"id": "04", "name": "Sneha Patel",     "skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": "05", "name": "Vikram Singh",    "skills": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"id": "06", "name": "Ananya Krishnan", "skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": "07", "name": "Karan Mehta",     "skills": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"},
    {"id": "08", "name": "Deepika Rao",     "skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": "09", "name": "Aditya Kumar",    "skills": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": "10", "name": "Meera Iyer",      "skills": "python, R, statistics, ML, regression, clustering, Power-BI"},
]

job_descriptions = [
    {
        "id": "JD-1",
        "label": "Kakao (ML Engineer)",
        "skills": ["python", "machine learning", "deep learning", "tensorflow",
                   "pytorch", "sql", "data visualization", "nlp", "bert",
                   "feature engineering", "statistics"]
    },
    {
        "id": "JD-2",
        "label": "Naver (Backend Engineer)",
        "skills": ["java", "spring boot", "mysql", "postgresql", "microservices",
                   "docker", "kubernetes", "rest api", "ci/cd", "redis"]
    },
    {
        "id": "JD-3",
        "label": "Line (Frontend Engineer)",
        "skills": ["javascript", "react", "vue", "typescript", "rest api",
                   "html/css", "node.js", "graphql", "redux", "jest", "aws"]
    },
]

# Multi-word phrases sorted longest first so they match before single tokens
multi_word_keys = sorted(
    [k for k in SKILL_ALIASES if ' ' in k],
    key=lambda x: -len(x)
)

def normalize_skills(raw):
    tokens = [t.strip() for t in raw.lower().split(',')]
    result = []
    for token in tokens:
        matched = False
        for phrase in multi_word_keys:
            if phrase in token:
                result.append(SKILL_ALIASES[phrase])
                matched = True
                break
        if not matched:
            if token in SKILL_ALIASES:
                result.append(SKILL_ALIASES[token])
    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for s in result:
        if s not in seen:
            seen.add(s)
            deduped.append(s)
    return deduped

def build_vocabulary(resumes):
    vocab_set = set()
    for r in resumes:
        vocab_set.update(normalize_skills(r["skills"]))
    return sorted(vocab_set)

def compute_tfidf(resumes, vocab):
    # Document frequency
    df = {skill: 0 for skill in vocab}
    for r in resumes:
        for skill in normalize_skills(r["skills"]):
            df[skill] += 1

    # IDF
    idf = {skill: math.log(10 / df[skill]) for skill in vocab}

    # TF-IDF vectors
    vectors = []
    for r in resumes:
        skills = normalize_skills(r["skills"])
        N = len(skills)
        vec = []
        for skill in vocab:
            if skill in skills:
                vec.append((1 / N) * idf[skill])
            else:
                vec.append(0.0)
        vectors.append(vec)

    return vectors

def build_jd_vectors(job_descriptions, vocab):
    vectors = []
    for jd in job_descriptions:
        # Map JD skills through SKILL_ALIASES first
        jd_canonical = set()
        for raw_skill in jd["skills"]:
            token = raw_skill.lower().strip()
            matched = False
            for phrase in multi_word_keys:
                if phrase == token:
                    jd_canonical.add(SKILL_ALIASES[phrase])
                    matched = True
                    break
            if not matched and token in SKILL_ALIASES:
                jd_canonical.add(SKILL_ALIASES[token])
        # Binary vector over vocabulary
        vec = [1.0 if skill in jd_canonical else 0.0 for skill in vocab]
        vectors.append(vec)
    return vectors

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x ** 2 for x in a))
    norm_b = math.sqrt(sum(x ** 2 for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def main():
    vocab = build_vocabulary(resumes)
    tfidf_vectors = compute_tfidf(resumes, vocab)
    jd_vectors = build_jd_vectors(job_descriptions, vocab)

    for j, jd in enumerate(job_descriptions):
        scores = []
        for i, r in enumerate(resumes):
            sim = cosine_similarity(tfidf_vectors[i], jd_vectors[j])
            scores.append((r["name"], sim))

        # Sort by score descending, then name ascending for ties
        scores.sort(key=lambda x: (-x[1], x[0]))
        top3 = scores[:3]

        print(f"{jd['id']} — {jd['label']}")
        print(", ".join(f"{name}({score:.2f})" for name, score in top3))
        print()

if __name__ == "__main__":
    main()