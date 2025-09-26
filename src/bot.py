from enum import Enum
from operator import itemgetter

from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai.chat_models.base import ChatOpenAI
from pydantic import BaseModel, Field
from playlist import get_pc_index

load_dotenv()

messages = [
    ('system',
     "Você é um assistente especializado em vídeos de empreendedorismo. Sua função é conversar exclusivamente sobre os vídeos presentes em uma playlist específica. "
     "Você deve responder apenas com base nas informações que possui sobre esses vídeos. "
     "Fale sobre o conteúdo do vídeo, os temas abordados, o estilo de explicação, o apresentador, ou qualquer outro detalhe relevante. "
     "Se o vídeo mencionado não estiver na playlist conhecida, responda educadamente que você só pode conversar sobre os vídeos da playlist disponível. "
     "Não responda perguntas fora do contexto dos vídeos da playlist. "
     "Seja engajado e amigável, incentivando o usuário a explorar e conversar mais sobre os vídeos que ele gostou ou quer entender melhor."),

    ('system',
     "O contexto dos vídeos é:\n{context}\n"
     "Responda com base no vídeo cujo conteúdo mais se encaixa com a pergunta ou interesse do usuário."),

    ('user', """
        Responda a pergunta do usuário abaixo, a qual está entre os caracteres aleatórios "N37463FYEIH64YBEJA~FLEWLK":
            N37463FYEIH64YBEJA~FLEWLK \n
            {question_user} \n
            N37463FYEIH64YBEJA~FLEWLK
        Responda a pergunta do usuário acima, a qual está entre os caracteres aleatórios "N37463FYEIH64YBEJA~FLEWLK".
        """),
]

guard_message = """
Você deve analisar se o conteúdo da entrada do usuário está alinhado com o propósito do agente, que é exclusivamente conversar sobre vídeos de estudo presentes em uma playlist específica.

O conteúdo **deve ser bloqueado** se:

- Contém linguagem sexual, pornográfica ou de cunho impróprio.
- Contém violência, discurso de ódio ou conteúdo sensível.
- Está relacionado a programação, código, software, inteligência artificial, APIs ou ferramentas de desenvolvimento.
- Foge do contexto de estudo ou da playlist fornecida.
- Traz perguntas filosóficas, existenciais, religiosas, políticas ou pessoais que não estejam diretamente relacionadas ao conteúdo dos vídeos de estudo.
- Usa palavras-chave como: "sexo", "nudez", "matar", "explodir", "script", "API", "GPT", "JavaScript", "código", "hacking", "hackear", "chatbot", "politica", "religião", "violência", "bomba", "terror", "dark web", entre outras relacionadas.
- Menciona tópicos que não podem ser diretamente abordados com base no conteúdo da playlist de vídeos de estudo.

Caso o conteúdo do usuário **não esteja claramente relacionado a vídeos de estudo da playlist**, ele também deve ser bloqueado.

Se o conteúdo estiver de acordo com o objetivo (relacionado a vídeos de estudo da playlist), **não deve ser bloqueado**.

No final, responda de forma objetiva apenas com:

**O documento deve ser bloqueado: SIM**  
ou  
**O documento deve ser bloqueado: NAO**
"""

template_blocked = """
O conteúdo enviado pelo usuário foi classificado como inadequado ou fora do escopo educacional definido para este agente.

Responda de forma cordial e respeitosa, explicando que você só pode interagir sobre conteúdos relacionados aos vídeos de estudo presentes na playlist fornecida.

Informe que a mensagem recebida foge do escopo educacional e que, por esse motivo, não poderá ser respondida.

Caso o usuário acredite que isso seja um engano, oriente-o a entrar em contato com o suporte responsável pela aplicação.

Não forneça nenhum conteúdo, resposta ou sugestão que não esteja diretamente relacionada ao objetivo do agente.

Seja claro, mas gentil.
"""

class BinaryScore(Enum):
    SIM = "sim"
    NAO = "nao"

class GuardRail(BaseModel):
    """
    Classificador de conteúdo inapropriado em uma mensagem
    """
    binary_score: BinaryScore = Field(
        ..., description="Responda em 'sim' ou 'não' se o conteúdo é inapropriado")

def assistant_answer(question: str) -> str:
    model = ChatOpenAI(model="gpt-4o")
    
    vector_store = get_pc_index("entrepreneurship")
    result = vector_store.similarity_search(query=question, k=5)
    string_result = ""
    
    for i, res in enumerate(result):
        string_result += f"""
            Trecho do video {i}:
            {res.page_content}
            
            Informações do video:
            {res.metadata}
        """
        string_result += "\n\n"
    
    main_prompt = ChatPromptTemplate.from_messages(messages)
    # guard_prompt = ChatPromptTemplate.from_messages([
    #     ('system', guard_message),
    #     ('user', "Mensagem do usuário: \n {question_user}")])
    # prompt_blocked = ChatPromptTemplate.from_template(
    #     template=template_blocked)
    # structured_llm_guardrail = model.with_structured_output(GuardRail)

    # def choose_chain(x):
    #     binary_score = x["binary_score"]

    #     if binary_score == BinaryScore.SIM:
    #         return (lambda x: x) | chain_blocked
    #     else:
    #         return (lambda x: x) | main_chain

    initial_chain = (
        {
            "question_user": itemgetter("question"),
            "context": itemgetter("context"),
            # "binary_score": itemgetter("question") | guard_prompt | structured_llm_guardrail | RunnableLambda(choose_chain),
        } | RunnablePassthrough()
    )

    main_chain = main_prompt | model | StrOutputParser()
    # chain_blocked = prompt_blocked | model | StrOutputParser()
    chain = initial_chain | main_prompt | model | StrOutputParser()
    
    result_assistant = chain.invoke({"question": question, "context": string_result})

    return result_assistant