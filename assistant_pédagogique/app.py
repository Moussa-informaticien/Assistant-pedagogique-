import streamlit as st
import os
import shutil
import time
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Chargement des variables d'environnement
load_dotenv()

# ====================== CONFIGURATION DE LA PAGE ======================
st.set_page_config(
    page_title="Bangs AI",
    page_icon=" ",
    layout="wide"
)

st.title("Bangs AI 👨🏻‍🎓")
st.caption("Basé sur le Knowledge Management")

# ====================== SIDEBAR ======================
with st.sidebar:
    st.header("Gestion des connaissances")
    
    uploaded_files = st.file_uploader(
        "Upload tes documents de cours (PDF)",
        type=["pdf"],
        accept_multiple_files=True
    )
    
    if st.button("🔄 Construire / Mettre à jour la base de connaissances", type="primary"):
        if uploaded_files:
            with st.spinner("Nettoyage de l'ancienne base + traitement des documents..."):
                
                # 1. Libère la référence en mémoire
                if "vectorstore" in st.session_state:
                    st.session_state.vectorstore = None
                
                # 2. Chemin writable sur Streamlit Cloud
                persist_directory = "/tmp/chroma_db"
                
                # 3. Suppression de l'ancienne base
                if os.path.exists(persist_directory):
                    try:
                        shutil.rmtree(persist_directory)
                        time.sleep(1)  # Laisse le temps de libérer les fichiers
                    except Exception as e:
                        st.warning(f"Impossible de supprimer l'ancienne base : {e}")
                
                # 4. Chargement des documents
                docs = []
                for file in uploaded_files:
                    temp_path = f"/tmp/temp_{file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(file.getbuffer())
                    
                    loader = PyPDFLoader(temp_path)
                    docs.extend(loader.load())
                    os.remove(temp_path)
                
                # 5. Découpage intelligent
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )
                splits = text_splitter.split_documents(docs)
                
                # 6. Embeddings gratuits (HuggingFace)
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
                
                # 7. Création de la base vectorielle
                vectorstore = Chroma.from_documents(
                    documents=splits,
                    embedding=embeddings,
                    persist_directory=persist_directory
                )
                
                st.session_state.vectorstore = vectorstore
                st.session_state.docs_count = len(splits)
                
                st.success(f"✅ Base de connaissances créée avec succès ! ({len(splits)} chunks)")
                st.rerun()  # Recharge proprement l'application
                
        else:
            st.warning("⚠️ Upload au moins un PDF d'abord.")

    st.divider()
    st.markdown("**Fonctionnalités :**")
    st.markdown("- Chat intelligent ancré sur tes cours")
    st.markdown("- Résumé automatique")
    st.markdown("- Génération de quiz")
    st.markdown("- Knowledge Management simple")

# ====================== INITIALISATION ======================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    persist_directory = "/tmp/chroma_db"
    
    if os.path.exists(persist_directory):
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        st.session_state.vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )
    else:
        st.session_state.vectorstore = None

# ====================== FONCTION DE RÉPONSE ======================
def get_response(question: str):
    if st.session_state.vectorstore is None:
        return "⚠️ Aucune base de connaissances disponible. Upload d'abord des documents dans la barre latérale."

    system_prompt = """Tu es un assistant pédagogique intelligent, clair et bienveillant.
Tu aides les étudiants à comprendre leurs cours.
Réponds UNIQUEMENT à partir du contexte fourni ci-dessous.
Si l'information n'est pas dans le contexte, dis-le clairement.
Explique de façon structurée et pédagogique.
Utilise un langage simple et accessible.

Contexte :
{context}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])

    # Modèle Groq
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.3
    )

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(
        st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4}),
        question_answer_chain
    )

    response = rag_chain.invoke({"input": question})
    return response["answer"]

# ====================== INTERFACE PRINCIPALE ======================
tab1, tab2, tab3 = st.tabs(["💬 Chat avec l'assistant", "📝 Résumé du cours", "🧠 Générer un Quiz"])

# ----- TAB 1 : CHAT -----
with tab1:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Pose ta question sur le cours..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Réflexion en cours..."):
                response = get_response(prompt)
                st.markdown(response)
        
        st.session_state.messages.append({"role": "assistant", "content": response})

# ----- TAB 2 : RÉSUMÉ -----
with tab2:
    st.subheader("Générer un résumé structuré du cours")
    if st.button("📝 Générer le résumé", type="primary"):
        if st.session_state.vectorstore:
            with st.spinner("Création du résumé..."):
                summary_prompt = "Fais un résumé clair, structuré et pédagogique de l'ensemble du contenu du cours. Organise-le avec des titres et sous-titres. Mets en évidence les points les plus importants."
                resume = get_response(summary_prompt)
                st.markdown(resume)
        else:
            st.warning("Charge d'abord des documents dans la barre latérale.")

# ----- TAB 3 : QUIZ -----
with tab3:
    st.subheader("Générer un quiz de révision")
    nb_questions = st.slider("Nombre de questions", 3, 10, 5)
    
    if st.button("🧠 Générer le quiz", type="primary"):
        if st.session_state.vectorstore:
            with st.spinner("Création du quiz..."):
                quiz_prompt = f"""
                À partir du contenu du cours, génère un quiz de {nb_questions} questions.
                
                Pour chaque question :
                - Pose une question claire
                - Propose 4 options (A, B, C, D)
                - Indique clairement la bonne réponse
                - Ajoute une courte explication
                
                Présente le tout de façon propre et lisible.
                """
                quiz = get_response(quiz_prompt)
                st.markdown(quiz)
        else:
            st.warning("Charge d'abord des documents dans la barre latérale.")

# ====================== FOOTER ======================
st.divider()
st.caption("Projet réalisé par Moussa Bangoura - KM-ENS")
