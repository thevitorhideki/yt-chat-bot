import streamlit as st
from playlist import create_pc_index, add_videos_to_pc_index
from bot import assistant_answer
import os

st.set_page_config(page_title="YT Chatbot", page_icon="💬", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar com navegação
with st.sidebar:
    st.header("🔧 Configurações")
    
    # Navegação entre páginas
    page = st.radio("Escolha uma página:", ["💬 Chat", "📊 Gerenciar Índices"])
    
    if page == "💬 Chat":
        st.subheader("💬 Chat")
        st.write("Chatbot especializado em vídeos de empreendedorismo")
        
        # Verificar configurações
        if not os.getenv("OPENAI_API_KEY"):
            st.error("⚠️ OPENAI_API_KEY não configurada!")
        else:
            st.success("✅ OpenAI configurada")
            
        if not os.getenv("PINECONE_API_KEY"):
            st.error("⚠️ PINECONE_API_KEY não configurada!")
        else:
            st.success("✅ Pinecone configurado")
        
        if st.button("Limpar conversa"):
            st.session_state.messages = []
            st.experimental_rerun()

# Página principal baseada na seleção
if page == "💬 Chat":
    st.title("💬 Chatbot com IA")
    st.caption("Chatbot especializado em vídeos de empreendedorismo. Usa GPT-4o e busca semântica no Pinecone.")

    # Exibe histórico
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Entrada do usuário
    prompt = st.chat_input("Digite sua mensagem...")
    if prompt:
        # Adiciona mensagem do usuário
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Gera resposta usando IA
        with st.spinner("🤔 Pensando..."):
            try:
                resposta = assistant_answer(prompt)
            except Exception as e:
                resposta = f"❌ Erro ao processar sua pergunta: {str(e)}\n\nPor favor, tente novamente ou verifique se o índice 'entrepreneurship' existe no Pinecone."

        # Exibe resposta e grava no histórico
        with st.chat_message("assistant"):
            st.markdown(resposta)
        st.session_state.messages.append({"role": "assistant", "content": resposta})

elif page == "📊 Gerenciar Índices":
    st.title("📊 Gerenciar Índices Pinecone")
    st.caption("Crie e configure novos índices para armazenar dados de vídeos.")
    
    # Verificar se as variáveis de ambiente estão configuradas
    if not os.getenv("PINECONE_API_KEY"):
        st.error("⚠️ Variável de ambiente PINECONE_API_KEY não encontrada!")
        st.info("Configure a variável PINECONE_API_KEY no arquivo .env")
    else:
        st.success("✅ PINECONE_API_KEY configurada")
    
    # Formulário para criar novo índice
    with st.form("create_index_form"):
        st.subheader("🆕 Criar Novo Índice")
        
        col1, col2 = st.columns(2)
        
        with col1:
            index_name = st.text_input(
                "Nome do Índice",
                placeholder="ex: entrepreneurship",
                help="Nome único para o índice (apenas letras, números e hífen)"
            )
            
            dimension = st.selectbox(
                "Dimensão dos Vetores",
                options=[1536, 768, 1024, 2048],
                index=0,
                help="Dimensão dos embeddings (1536 para text-embedding-3-small)"
            )
        
        with col2:
            metric = st.selectbox(
                "Métrica de Similaridade",
                options=["cosine", "euclidean", "dotproduct"],
                index=0,
                help="Métrica usada para calcular similaridade entre vetores"
            )
            
            cloud_region = st.selectbox(
                "Região da Nuvem",
                options=["us-east-1", "us-west-2", "eu-west-1", "ap-southeast-1"],
                index=0,
                help="Região onde o índice será hospedado"
            )
        
        # Configurações adicionais
        st.subheader("⚙️ Configurações Adicionais")
        
        playlist_url = st.text_input(
            "URL da Playlist do YouTube (Opcional)",
            placeholder="https://www.youtube.com/playlist?list=...",
            help="URL da playlist para popular automaticamente o índice"
        )
        
        chunk_size = st.slider(
            "Tamanho dos Chunks",
            min_value=500,
            max_value=2000,
            value=1000,
            step=100,
            help="Tamanho dos pedaços de texto para processamento"
        )
        
        chunk_overlap = st.slider(
            "Sobreposição dos Chunks",
            min_value=50,
            max_value=500,
            value=200,
            step=50,
            help="Sobreposição entre chunks para manter contexto"
        )
        
        # Botão de submissão
        submitted = st.form_submit_button("🚀 Criar Índice", type="primary")
        
        if submitted:
            if not index_name:
                st.error("❌ Nome do índice é obrigatório!")
            elif not index_name.replace("-", "").replace("_", "").isalnum():
                st.error("❌ Nome do índice deve conter apenas letras, números, hífen e underscore!")
            else:
                try:
                    with st.spinner("🔄 Criando índice..."):
                        # Criar o índice
                        create_pc_index(index_name)
                        st.success(f"✅ Índice '{index_name}' criado com sucesso!")
                        
                        # Se URL da playlist foi fornecida, popular o índice
                        if playlist_url:
                            with st.spinner("🔄 Populando índice com dados da playlist..."):
                                add_videos_to_pc_index(index_name, playlist_url)
                                st.success("✅ Índice populado com dados da playlist!")
                        
                        st.balloons()
                        
                except Exception as e:
                    st.error(f"❌ Erro ao criar índice: {str(e)}")
    
    # Seção para listar índices existentes
    st.divider()
    st.subheader("📋 Índices Existentes")
    
    try:
        from pinecone import Pinecone
        pc = Pinecone(os.getenv("PINECONE_API_KEY"))
        indexes = pc.list_indexes()
        
        if indexes:
            for index in indexes:
                with st.expander(f"📁 {index.name}"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Dimensão", index.dimension)
                    with col2:
                        st.metric("Métrica", index.metric)
                    with col3:
                        st.metric("Status", "Ativo" if index.status.ready else "Preparando")
        else:
            st.info("Nenhum índice encontrado.")
            
    except Exception as e:
        st.error(f"❌ Erro ao listar índices: {str(e)}")
