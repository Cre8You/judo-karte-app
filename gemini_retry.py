"""Retry transient Gemini service failures (503) on the same model."""

from time import sleep

import gemini_client
from gemini_errors import is_service_unavailable_error

# 混雑（503）のときは同じモデルで1回だけ再試行し、だめなら次の無料モデルへ移る。
# 切り替え先のモデルが5つに増えたので、1つのモデルで何度も待つより早く結果が出やすい。
RETRY_DELAYS = (2,)


def open_stream_with_retry(client, model_id: str, prompt: str):
    for retry_index in range(len(RETRY_DELAYS) + 1):
        try:
            return gemini_client.open_stream(client, model_id, prompt)
        except Exception as exc:
            if not is_service_unavailable_error(exc) or retry_index == len(RETRY_DELAYS):
                raise
            sleep(RETRY_DELAYS[retry_index])
