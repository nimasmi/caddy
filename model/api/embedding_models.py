import logging
import os

from langchain_aws import BedrockEmbeddings
from langchain_core.embeddings import FakeEmbeddings
from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings

from api.config import EMBEDDING_DIMENSION

logger = logging.getLogger(__name__)


def load_embedding_model(model_identifier: str):
    logger.debug("Loading embedding model %s", model_identifier)
    if model_identifier == "cohere.embed-english-v3":
        return BedrockEmbeddings(
            model_id=model_identifier, region_name=os.environ["OPENSEARCH_AWS_REGION"]
        )
    if model_identifier == "fake":
        return FakeEmbeddings(size=EMBEDDING_DIMENSION)
    if model_identifier == "text-embedding-3-large":
        # NOTE Torchbox hack to use LiteLLM
        # Check whether we should use LiteLLM proxy or Azure OpenAI directly
        if os.environ.get("USE_LITE_LLM", "false").lower() == "true":
            logger.debug("Loading text-embedding-3-large with LITELLM")
            return OpenAIEmbeddings(
                model=model_identifier,
                openai_api_key=os.environ.get("LITELLM_MASTER_KEY", "sk-dummy-key"),
                openai_api_base=os.environ.get(
                    "LLM_GATEWAY_URL", "http://litellm:4000"
                ),
                dimensions=EMBEDDING_DIMENSION,
                chunk_size=1000,
            )
        else:
            return AzureOpenAIEmbeddings(
                model=model_identifier, chunk_size=1000, dimensions=EMBEDDING_DIMENSION
            )
    msg = "model_name=%s not recognised"
    raise ValueError(msg, model_identifier)
