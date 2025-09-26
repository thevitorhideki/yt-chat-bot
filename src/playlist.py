from langchain_core.documents import Document
import yt_dlp
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from pathlib import Path


load_dotenv()

playlist_url = "https://www.youtube.com/playlist?list=PLQ-uHSnFig5M9fW16o2l35jrfdsxGknNB"

def get_base_path():
    """Retorna o caminho base do projeto"""
    return Path(__file__).parent

def get_transcripts_path():
    """Retorna o caminho para a pasta de transcrições"""
    return get_base_path() / "transcripts"


def get_video_transcript(video_id: str):
    """Obtém a transcrição de um vídeo a partir do arquivo local"""
    try:
        transcript_path = get_transcripts_path() / f"{video_id}.txt"
        
        # Verificar se o arquivo existe
        if not transcript_path.exists():
            raise FileNotFoundError(f"Arquivo de transcrição não encontrado: {transcript_path}")
        
        with open(transcript_path, "r", encoding="utf-8") as f:
            transcript_text = f.read()

        return transcript_text
    
    except FileNotFoundError as e:
        print(f"❌ Erro: {e}")
        raise
    except UnicodeDecodeError as e:
        print(f"❌ Erro de codificação ao ler arquivo {video_id}: {e}")
        raise
    except Exception as e:
        print(f"❌ Erro inesperado ao ler transcrição {video_id}: {e}")
        raise


def get_playlist_info(playlist_url: str):
    """Obtém informações de uma playlist do YouTube"""
    try:
        YDL_OPTS = {
            'quiet': True,
            'extract_flat': True,
            'force_generic_extractor': True
        }

        with yt_dlp.YoutubeDL(YDL_OPTS) as ydl:
            playlist_dict = ydl.extract_info(playlist_url, download=False)

            if not playlist_dict or 'entries' not in playlist_dict:
                raise ValueError("Playlist não encontrada ou vazia")

            videos_info = []
            for video_info in playlist_dict['entries']:
                try:
                    video_url = video_info['url']

                    with yt_dlp.YoutubeDL({'quiet': True}) as ydl_video:
                        info_dict = ydl_video.extract_info(video_url, download=False)

                        title = info_dict.get('title', 'N/A')
                        video_id = info_dict.get('id', 'N/A')
                        author = info_dict.get('uploader', 'N/A')
                        channel_url = info_dict.get('channel_url', 'N/A')
                        views = info_dict.get('view_count', 0)
                        likes = info_dict.get('like_count', 0)
                        length = info_dict.get('duration', 0)
                        description = info_dict.get('description', '')

                        # Tentar obter transcrição, mas continuar se falhar
                        try:
                            transcript_text = get_video_transcript(video_id)
                        except Exception as transcript_error:
                            print(f"⚠️ Aviso: Não foi possível obter transcrição para {video_id}: {transcript_error}")
                            transcript_text = "Transcrição não disponível"

                        videos_info.append({
                            "title": title,
                            "video_id": video_id,
                            "author": author,
                            "channel_url": channel_url,
                            "views": views,
                            "likes": likes,
                            "length": length,
                            "description": description,
                            "transcript_text": transcript_text
                        })
                
                except Exception as video_error:
                    print(f"⚠️ Aviso: Erro ao processar vídeo {video_info.get('url', 'desconhecido')}: {video_error}")
                    continue

            return videos_info

    except Exception as e:
        print(f"❌ Erro ao obter informações da playlist {playlist_url}: {e}")
        raise


def create_pc_index(name: str):
    """Cria um novo índice no Pinecone"""
    try:
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise ValueError("PINECONE_API_KEY não encontrada nas variáveis de ambiente")
        
        pc = Pinecone(api_key)

        if not pc.has_index(name):
            print(f"🔄 Criando índice '{name}' no Pinecone...")
            pc.create_index(
                name=name,
                dimension=1536,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
            print(f"✅ Índice '{name}' criado com sucesso!")
        else:
            print(f"ℹ️ Índice '{name}' já existe")
    
    except Exception as e:
        print(f"❌ Erro ao criar índice '{name}': {e}")
        raise


def get_pc_index(name: str):
    """Obtém uma conexão com um índice do Pinecone"""
    try:
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise ValueError("PINECONE_API_KEY não encontrada nas variáveis de ambiente")
        
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            dimensions=1536
        )

        pc = Pinecone(api_key)
        
        # Verificar se o índice existe
        if not pc.has_index(name):
            raise ValueError(f"Índice '{name}' não existe no Pinecone")
        
        pc_index = pc.Index(name)
        vector_store = PineconeVectorStore(
            embedding=embeddings,
            index=pc_index
        )

        return vector_store
    
    except Exception as e:
        print(f"❌ Erro ao conectar com índice '{name}': {e}")
        raise


def add_videos_to_pc_index(name: str, playlist_url: str):
    """Adiciona vídeos de uma playlist ao índice do Pinecone"""
    try:
        print(f"🔄 Conectando ao índice '{name}'...")
        vector_store = get_pc_index(name)
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200)

        print(f"🔄 Obtendo informações da playlist...")
        videos_info = get_playlist_info(playlist_url)
        
        print(f"🔄 Processando {len(videos_info)} vídeos...")
        for i, video_info in enumerate(videos_info, 1):
            try:
                print(f"📹 Processando vídeo {i}/{len(videos_info)}: {video_info.get('title', 'Sem título')}")
                
                texts = splitter.split_text(video_info["transcript_text"])
                
                documents = []
                for text in texts:
                    chunk_document = Document(
                        page_content=text,
                        metadata={
                            **video_info,
                        }
                    )
                    documents.append(chunk_document)
                
                vector_store.add_documents(documents)
                
                print(f"✅ Vídeo {i} adicionado com sucesso!")
                
            except Exception as video_error:
                print(f"⚠️ Erro ao processar vídeo {video_info.get('video_id')}: {video_error}")
                continue
        
        print(f"✅ Todos os vídeos processados com sucesso!")
    
    except Exception as e:
        print(f"❌ Erro ao adicionar vídeos ao índice '{name}': {e}")
        raise


def query_pc_index(name: str, query: str):
    """Realiza uma busca de similaridade no índice do Pinecone"""
    try:
        vector_store = get_pc_index(name)
        
        if not query or not query.strip():
            raise ValueError("Query não pode estar vazia")
        
        print(f"🔍 Buscando por: '{query}' no índice '{name}'")
        results = vector_store.similarity_search(query)
        
        print(f"✅ Encontrados {len(results)} resultados")
        return results
    
    except Exception as e:
        print(f"❌ Erro ao buscar no índice '{name}': {e}")
        raise
