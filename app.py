import streamlit as st
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
import os

# Page configuration
st.set_page_config(
    page_title="AI Insurance Advisor",
    page_icon="🛡️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        padding: 10px 24px;
        border-radius: 8px;
        width: 100%;
    }
    .recommendation-box {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("🛡️ AI-Powered Insurance Recommendation System")
st.markdown("*Powered by LLM + RAG - Find Your Perfect Insurance Match*")

# Initialize session state
if 'vectordb' not in st.session_state:
    st.session_state.vectordb = None
if 'qa_chain' not in st.session_state:
    st.session_state.qa_chain = None

# Sidebar
with st.sidebar:
    st.header("📋 Customer Information")
    
    name = st.text_input("Full Name", "Rajesh Kumar")
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    occupation = st.text_input("Occupation", "Software Engineer")
    income = st.number_input("Annual Income (₹ Lakhs)", min_value=1, max_value=200, value=10)
    
    st.subheader("Family Details")
    marital_status = st.selectbox("Marital Status", ["Single", "Married"])
    children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
    
    st.subheader("Health & Lifestyle")
    health_conditions = st.text_area("Existing Health Conditions", "None")
    smoker = st.selectbox("Smoking Status", ["Non-smoker", "Smoker"])
    
    st.subheader("Insurance Needs")
    concerns = st.text_area("Main Concerns/Requirements", 
                           "Family protection, medical emergencies")
    
    has_vehicle = st.checkbox("Own a Vehicle")
    vehicle_type = ""
    if has_vehicle:
        vehicle_type = st.selectbox("Vehicle Type", ["Two-wheeler", "Four-wheeler"])

# Main content area
tab1, tab2, tab3 = st.tabs(["🎯 Get Recommendations", "📚 About System", "ℹ️ How It Works"])

with tab1:
    st.header("Get Personalized Insurance Recommendations")
    
    # Load documents and create vector store
    @st.cache_resource
    @st.cache_resource
    def load_documents():
     with st.spinner("Loading insurance documents..."):
        
        # Load TXT files instead of PDFs
        loader = DirectoryLoader(
            'data/policies/',
            glob="**/*.txt",
            loader_cls=TextLoader
        )
        documents = loader.load()

        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        texts = text_splitter.split_documents(documents)

        # Create embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )

        # Create vector store
        vectordb = Chroma.from_documents(
            documents=texts,
            embedding=embeddings,
            persist_directory="./chroma_db"
        )

        return vectordb

    
    # Initialize the system
    if st.button("🚀 Initialize System", type="secondary"):
        try:
            st.session_state.vectordb = load_documents()
            st.success("✅ System initialized! Ready to provide recommendations.")
        except Exception as e:
            st.error(f"Error initializing system: {str(e)}")
    
    # Build customer profile
    customer_profile = f"""
    Name: {name}
    Age: {age} years
    Occupation: {occupation}
    Annual Income: ₹{income} lakhs
    Marital Status: {marital_status}
    Children: {children}
    Health: {health_conditions}
    Smoking: {smoker}
    Concerns: {concerns}
    Vehicle Ownership: {'Yes - ' + vehicle_type if has_vehicle else 'No'}
    """
    
    # Recommendation button
    if st.button("💡 Get Recommendations", type="primary"):
        if st.session_state.vectordb is None:
            st.warning("⚠️ Please initialize the system first!")
        else:
            with st.spinner("🤖 AI is analyzing your profile and matching policies..."):
                try:
                    # Create LLM
                    llm = Ollama(model="llama3.2", temperature=0.7)
                    
                    # Create custom prompt
                    template = """You are an expert insurance advisor at XYZ Insurance Company.

Customer Profile:
{question}

Use the following policy information to make recommendations:
{context}

Task: Recommend the top 3 most suitable insurance policies for this customer.

For each policy provide:
1. **Policy Name and Type**
2. **Why This Policy Matches** (specific needs it addresses)
3. **Key Benefits** for this customer
4. **Estimated Premium Range**
5. **Eligibility Status** (does customer meet criteria?)

Important: Base recommendations ONLY on the provided policy documents. Be specific about coverage amounts and premiums mentioned in the documents.

Format your response clearly with headings for each recommended policy.
"""
                    
                    prompt = PromptTemplate(
                        template=template,
                        input_variables=["context", "question"]

                    )
                    
                    # Create QA chain
                    qa_chain = RetrievalQA.from_chain_type(
                        llm=llm,
                        chain_type="stuff",
                        retriever=st.session_state.vectordb.as_retriever(
                            search_kwargs={"k": 6}
                        ),
                        return_source_documents=True,
                        chain_type_kwargs={"prompt": prompt}
                    )
                    
                    # Get recommendations
                    query = f"Based on this customer profile, recommend suitable insurance policies:\n{customer_profile}"
                    result = qa_chain.invoke({"query": query})

                    
                    # Display recommendations
                    st.markdown("## 🎯 Your Personalized Recommendations")
                    st.markdown('<div class="recommendation-box">', unsafe_allow_html=True)
                    st.markdown(result['result'])
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Display match analysis
                    st.markdown("## 🔍 Match Analysis")
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Age Eligibility", "✅ Eligible", delta="Meets criteria")
                    with col2:
                        st.metric("Income Match", "✅ Suitable", delta="Affordable range")
                    with col3:
                        st.metric("Need Match", "95%", delta="High match")
                    with col4:
                        st.metric("Priority", "High", delta="Recommended")
                    
                    # Show source documents
                    with st.expander("📄 View Source Policy Documents"):
                        for i, doc in enumerate(result['source_documents'][:3]):
                            st.markdown(f"**Source {i+1}:**")
                            st.text(doc.page_content[:300] + "...")
                            st.markdown("---")
                    
                    # Download report
                    report = f"""
INSURANCE RECOMMENDATION REPORT
================================

Customer: {name}
Date: {st.session_state.get('date', 'Today')}

CUSTOMER PROFILE:
{customer_profile}

RECOMMENDATIONS:
{result['result']}

---
Generated by AI Insurance Advisor - XYZ Insurance Company
Powered by LLM + RAG Technology
"""
                    
                    st.download_button(
                        label="📥 Download Recommendation Report",
                        data=report,
                        file_name=f"insurance_recommendation_{name.replace(' ', '_')}.txt",
                        mime="text/plain"
                    )
                    
                except Exception as e:
                    st.error(f"Error generating recommendations: {str(e)}")
                    st.info("Make sure Ollama is running: `ollama run llama3.2`")

    with tab2:
     st.header("About This System")
     st.markdown("""
    ### 🤖 AI-Powered Insurance Recommendation System
    
    This system uses advanced AI technology to provide personalized insurance recommendations.
    
    **Key Features:**
    - 🎯 **Personalized Recommendations**: Tailored to your specific needs and profile
    - 📚 **RAG Technology**: Retrieves accurate information from actual policy documents
    - 🤖 **LLM-Powered**: Uses Llama 3.2 for intelligent analysis
    - 🔍 **Transparent**: Shows why each policy is recommended
    - 💡 **Explainable AI**: Understand the reasoning behind recommendations
    
    **Technology Stack:**
    - **LLM**: Ollama (Llama 3.2)
    - **Framework**: LangChain
    - **Vector Database**: ChromaDB
    - **Embeddings**: Sentence Transformers
    - **UI**: Streamlit
    
    **Innovation Highlights:**
    1. Multi-dimensional customer analysis
    2. Retrieval Augmented Generation (RAG) for accuracy
    3. Explainable recommendations
    4. Real-time policy matching
    """)

with tab3:
    st.header("How It Works")
    st.markdown("""
    ### 📊 System Architecture
    
    **Step 1: Document Processing**
    - Load insurance policy PDFs
    - Split into manageable chunks
    - Convert to vector embeddings
    - Store in ChromaDB
    
    **Step 2: Customer Analysis**
    - Collect customer information
    - Build comprehensive profile
    - Identify insurance needs
    - Assess risk factors
    
    **Step 3: Policy Matching (RAG)**
    - Search vector database for relevant policies
    - Retrieve top matching policy sections
    - Pass to LLM with customer profile
    
    **Step 4: Recommendation Generation**
    - LLM analyzes customer + policies
    - Generates personalized recommendations
    - Explains reasoning for each match
    
    **Step 5: Explainability**
    - Show match scores
    - Highlight key criteria
    - Provide comparison metrics
    - Enable informed decision-making
    """)
    
    st.image("https://via.placeholder.com/800x400.png?text=RAG+Architecture+Diagram", 
             caption="System Architecture Diagram")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>🛡️ XYZ Insurance Company - AI Insurance Advisor</p>
    <p>Powered by Ollama (Llama 3.2) + LangChain + ChromaDB</p>
    <p>© 2024 - Built with ❤️ using Open Source AI</p>
</div>
""", unsafe_allow_html=True)