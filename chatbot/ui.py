import streamlit as st
import requests
import tempfile

st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")

backend_url = "http://localhost:8000/chat"

# Sidebar info + Clear Chat button + File Upload
with st.sidebar:
    st.title("🤖 AI Chatbot")
    st.markdown("""
    Welcome! This is your AI assistant.
    Type your message below and get instant responses.

    - Your chat history is shown above the input box.
    - Click 'Clear Chat' to start over.
    - Upload Excel files to analyze your data!
    """)
    
    if st.button("Clear Chat"):
        st.session_state['history'] = []
        if 'uploaded_file_path' in st.session_state:
            del st.session_state['uploaded_file_path']
    
    st.markdown("---")
    st.subheader("📊 Excel File Upload")
    
    uploaded_file = st.file_uploader("Upload Excel file", type=['xlsx', 'xls'], key="excel_uploader")
    
    if uploaded_file is not None:
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            st.session_state['uploaded_file_path'] = tmp_file.name
            st.session_state['uploaded_file_name'] = uploaded_file.name
        
        st.success(f"✅ File uploaded: {uploaded_file.name}")
        st.info("You can now ask questions about your Excel file!")
        
        # Quick actions for Excel file
        st.markdown("**Quick actions:**")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📋 Get Summary", key="summary_btn"):
                user_display_msg = f"📋 Get summary of {uploaded_file.name}"
                summary_query = f"Please provide a summary of the Excel file [Excel file: {st.session_state['uploaded_file_path']}]"
                st.session_state['history'].append({"role": "user", "content": user_display_msg})
                
                with st.spinner('Analyzing file...'):
                    response = requests.post(backend_url, json={
                        "message": summary_query,
                        "session_id": st.session_state['session_id']
                    })
                    if response.status_code == 200:
                        data = response.json()
                        bot_response = data.get('response', '')
                        if bot_response:
                            st.session_state['history'].append({"role": "bot", "content": bot_response})
                        st.rerun()
        
        with col2:
            if st.button("🔍 View Data", key="view_btn"):
                user_display_msg = f"🔍 View data from {uploaded_file.name}"
                view_query = f"Show me the data from Excel file [Excel file: {st.session_state['uploaded_file_path']}]"
                st.session_state['history'].append({"role": "user", "content": user_display_msg})
                
                with st.spinner('Loading data...'):
                    response = requests.post(backend_url, json={
                        "message": view_query,
                        "session_id": st.session_state['session_id']
                    })
                    if response.status_code == 200:
                        data = response.json()
                        bot_response = data.get('response', '')
                        if bot_response:
                            st.session_state['history'].append({"role": "bot", "content": bot_response})
                        st.rerun()
    
    elif 'uploaded_file_path' in st.session_state:
        st.info(f"📊 Active file: {st.session_state.get('uploaded_file_name', 'Excel file')}")
        st.success("You can ask questions about your Excel file!")

if 'history' not in st.session_state:
    st.session_state['history'] = []

if 'session_id' not in st.session_state:
    import uuid
    st.session_state['session_id'] = str(uuid.uuid4())

if 'waiting_for_query' not in st.session_state:
    st.session_state['waiting_for_query'] = False

if 'processed_urls' not in st.session_state:
    st.session_state['processed_urls'] = []

# Custom CSS for styling
st.markdown("""
    <style>
    .main .block-container {
        max-width: 80%;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    .user-bubble {
        background: linear-gradient(90deg, #4f8cff 0%, #235390 100%);
        color: white; border-radius: 16px 16px 4px 16px;
        padding: 10px 16px; margin: 8px 0;
        max-width: 70%; display: inline-block;
    }
    .bot-bubble {
        background: #f1f0f0; color: #222;
        border-radius: 16px 16px 16px 4px;
        padding: 15px 20px; margin: 8px 0;
        max-width: 85%; display: inline-block;
        line-height: 1.5; font-size: 16px;
    }
    </style>
""", unsafe_allow_html=True)

# Status display section
if st.session_state.get('waiting_for_query', False):
    urls = st.session_state.get('processed_urls', [])
    if urls:
        st.info(f"🔧 **Ready!** I've processed {len(urls)} URLs and created embeddings. Ask me anything about the content!")
        with st.expander("📎 Processed URLs"):
            for i, url in enumerate(urls, 1):
                st.write(f"{i}. {url}")

# Chat messages display (without separate container)
for msg in st.session_state['history']:
    if msg['role'] == 'user':
        col1, col2 = st.columns([1, 4])
        with col2:
            st.markdown(f"<div style='text-align: right;'><div class='user-bubble'>{msg['content']}</div></div>", unsafe_allow_html=True)
    else:
        col1, col2 = st.columns([6, 1])
        with col1:
            st.markdown(f"<div class='bot-bubble'>{msg['content']}</div>", unsafe_allow_html=True)

# Add some space between chat and input
st.markdown("<br><br>", unsafe_allow_html=True)

# Input form at bottom with more spacing
with st.form(key="chat_form", clear_on_submit=True):
    st.markdown("---")  # Visual separator
    cols = st.columns([8,1])
    with cols[0]:
        user_input = st.text_input("Type your message and press Enter", key="user_input", label_visibility="collapsed")
    with cols[1]:
        send = st.form_submit_button("Send", use_container_width=True)

    if send and user_input:
        # Check if there's an uploaded Excel file and modify the query accordingly
        final_message = user_input
        if 'uploaded_file_path' in st.session_state:
            # If the user's message doesn't already mention the file, add it
            if st.session_state['uploaded_file_path'] not in user_input:
                final_message = f"{user_input} [Excel file: {st.session_state['uploaded_file_path']}]"
        
        # Add ONLY the original user message to session state for display
        st.session_state['history'].append({"role": "user", "content": user_input})
        
        # Show loading message
        with st.spinner('Getting response...'):
            # Send the enhanced message to backend with session ID
            request_data = {
                "message": final_message,
                "session_id": st.session_state['session_id']
            }
            response = requests.post(backend_url, json=request_data)
            
            if response.status_code == 200:
                data = response.json()
                bot_response = data.get('response', '')
                status = data.get('status', 'normal_chat')
                
                if bot_response:
                    st.session_state['history'].append({"role": "bot", "content": bot_response})
                
                # Handle URL detection status
                if status == 'processing_urls':
                    urls_detected = data.get('urls_detected', [])
                    st.session_state['waiting_for_query'] = True
                    st.session_state['processed_urls'] = urls_detected
                    st.info(f"🔧 Processing {len(urls_detected)} URLs. Please ask your question about the content!")
                elif status == 'success':
                    docs_found = data.get('documents_found', 0)
                    st.session_state['waiting_for_query'] = False
                    st.session_state['processed_urls'] = []
                    if docs_found > 0:
                        st.success(f"✅ Found {docs_found} relevant documents to answer your question!")
                elif status == 'error':
                    st.session_state['waiting_for_query'] = False
                    st.session_state['processed_urls'] = []
                    st.error("❌ An error occurred while processing your request.")
                
                st.rerun()  # Force page refresh to show new messages
            else:
                st.error("Backend error: " + str(response.status_code))
                # Remove the user message if there was an error
                if st.session_state['history'] and st.session_state['history'][-1]['role'] == 'user':
                    st.session_state['history'].pop()
