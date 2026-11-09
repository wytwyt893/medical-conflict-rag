"""远程Embedding预备接口；默认不联网，不加载模型，不改变已有BGE入口。

只实现OpenAI兼容Embedding，不代表合作方完整RAG服务。
真实地址仅放configs/local.toml，凭据仅从环境变量读取。
用RemoteEmbeddingConfig(**local_config['remote_embedding'])读取本机配置；
构造Adapter本身不联网，build_index/retrieve时才可能编码。
索引目录可使用adapter.index_namespace；版本未知不能据此宣称服务权重已固定。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np

from .contracts import IdentityError
from .retrieval import DenseIndex, DenseRetriever


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class RemoteEmbeddingConfig:
    endpoint: str = field(default='', repr=False)
    model: str = 'qwen3-embedding-0.6B'
    dimension: int = 1024
    service_revision: str | None = None  # 模型ID不能证明服务器权重版本，未知保留None。
    network_access_confirmed: bool = False
    api_key_env: str = ''
    timeout_seconds: float = 30.0
    batch_size: int = 1
    query_prefix: str = ''
    document_prefix: str = ''

    def __post_init__(self):
        if (type(self.model) is not str or not self.model.strip()
                or type(self.dimension) is not int or self.dimension < 1
                or type(self.batch_size) is not int or self.batch_size < 1
                or type(self.network_access_confirmed) is not bool
                or type(self.timeout_seconds) not in (int, float)
                or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0
                or self.service_revision is not None and
                    (type(self.service_revision) is not str or not self.service_revision.strip())
                or type(self.api_key_env) is not str
                or self.api_key_env and not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', self.api_key_env)
                or any(type(s) is not str for s in [self.endpoint, self.query_prefix, self.document_prefix])):
            raise ValueError('远程Embedding配置无效；凭据只能配置环境变量名')
        if self.endpoint:
            parts = urlsplit(self.endpoint)
            if (parts.scheme not in ('http', 'https') or not parts.hostname
                    or parts.username or parts.password or parts.query or parts.fragment
                    or not parts.path.endswith('/embeddings')
                    or any(c.isspace() for c in self.endpoint)):
                raise ValueError('需要完整Embedding地址；禁止URL内的凭据、查询参数或片段')
        elif self.network_access_confirmed:
            raise ValueError('确认实际访问后仍需填写Embedding地址')


@dataclass(frozen=True)
class RemoteEncoderSpec:
    """独立于BGE的身份，不把配置摘要冒充权重SHA或已确认的服务版本。"""
    model: str
    dimension: int
    service_revision: str | None
    endpoint_sha256: str
    query_prefix: str
    document_prefix: str
    simulation: bool
    asset_id: str = 'remote_openai_embedding'
    api_format: str = 'openai_embeddings_float_v1'
    pooling: str = 'server_defined_unverified'
    normalization: str = 'client_l2_float32'
    compute_dtype: str = 'server_unreported'


class RemoteEmbeddingError(RuntimeError):
    """失败时停止；不自动重试、换模型或换索引。"""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        raise RemoteEmbeddingError('Embedding接口发生重定向，停止且不转发请求')


class RemoteEmbeddingAdapter:
    def __init__(self, config: RemoteEmbeddingConfig):
        self._config = config
        self._fixture_transport = None
        self.last_usage = None
        self._spec = self._make_spec(False)

    @property
    def config(self):
        return self._config

    def _make_spec(self, simulation):
        c = self.config
        return RemoteEncoderSpec(c.model, c.dimension, c.service_revision, _sha(c.endpoint),
                                 c.query_prefix, c.document_prefix, simulation)

    @property
    def spec(self):
        return self._spec

    @classmethod
    def for_cpu_check(cls, config: RemoteEmbeddingConfig, transport: Callable):
        """仅接收内存假响应；simulation身份不能与真实索引互用。"""
        if not callable(transport):
            raise TypeError('CPU检查需要可调用的假响应接口')
        instance = cls(config)
        instance._fixture_transport = transport
        instance._spec = instance._make_spec(True)
        return instance

    @property
    def index_namespace(self):
        return self.spec.asset_id + '_' + _sha(asdict(self.spec))

    def _post(self, body, max_response_bytes):
        if not self.config.network_access_confirmed:
            raise RemoteEmbeddingError('Linux授权访问方式尚未确认，远程Embedding调用保持关闭')
        headers = {'Content-Type': 'application/json'}
        if self.config.api_key_env:
            token = os.environ.get(self.config.api_key_env)
            if not token:
                raise RemoteEmbeddingError('未设置所配置的凭据环境变量')
            headers['Authorization'] = 'Bearer ' + token
        request = Request(self.config.endpoint, data=json.dumps(body, ensure_ascii=False,
                          allow_nan=False).encode(), headers=headers, method='POST')
        # 不继承HTTP_PROXY等配置，不跟随重定向；访问方案确认后只请求指定地址。
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        try:
            with opener.open(request, timeout=self.config.timeout_seconds) as response:
                if response.status != 200:
                    raise RemoteEmbeddingError('Embedding返回非200状态')
                raw = response.read(max_response_bytes + 1)
            if len(raw) > max_response_bytes:
                raise RemoteEmbeddingError('Embedding响应超过大小上限')
            return json.loads(raw)
        except HTTPError as exc:
            raise RemoteEmbeddingError(f'Embedding HTTP {exc.code}；不记录服务错误正文、不重试') from None
        except (URLError, TimeoutError, OSError):
            raise RemoteEmbeddingError('Embedding连接失败或超时；不重试、不自动改路由') from None
        except (ValueError, UnicodeError):
            raise RemoteEmbeddingError('Embedding响应不是有效JSON；不记录响应正文') from None

    def _encode(self, texts: Sequence[str], prefix: str):
        self.last_usage = None
        if (isinstance(texts, (str, bytes)) or not texts
                or any(type(s) is not str or not s.strip() for s in texts)):
            raise ValueError('Embedding输入须为非空文本列表')
        if self._fixture_transport is None and not self.config.network_access_confirmed:
            raise RemoteEmbeddingError('Linux授权访问方式尚未确认，远程Embedding调用保持关闭')
        batches, usages = [], []
        for start in range(0, len(texts), self.config.batch_size):
            values = [prefix + s for s in texts[start:start+self.config.batch_size]]
            body = {'model': self.config.model, 'input': values, 'encoding_format': 'float'}
            # 不假定服务支持dimensions、自动截断或其他扩展参数；严格检查实际输出维度。
            result = (self._fixture_transport(body) if self._fixture_transport is not None
                      else self._post(body, len(values) * self.spec.dimension * 32 + 65536))
            if not isinstance(result, dict) or result.get('model') != self.spec.model:
                raise IdentityError('远程Embedding返回的模型身份与请求不一致')
            data = result.get('data')
            if not isinstance(data, list) or len(data) != len(values):
                raise IdentityError('Embedding响应数量与输入不一致')
            rows = [None] * len(values)
            for entry in data:
                if not isinstance(entry, dict):
                    raise IdentityError('Embedding响应行格式无效')
                i, vector = entry.get('index'), entry.get('embedding')
                if (type(i) is not int or not 0 <= i < len(values) or rows[i] is not None
                        or not isinstance(vector, list) or len(vector) != self.spec.dimension
                        or any(type(v) not in (int, float) for v in vector)):
                    raise IdentityError('Embedding序号重复/缺失、维度或数值类型错误')
                rows[i] = vector
            matrix = np.asarray(rows, dtype=np.float64)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            if not np.isfinite(matrix).all() or not np.isfinite(norms).all() or (norms <= 0).any():
                raise IdentityError('Embedding含零向量或非有限数值')
            batches.append((matrix / norms).astype(np.float32))
            usage = result.get('usage')
            if usage is not None:
                if (not isinstance(usage, dict) or any(type(v) is not int or v < 0 for v in usage.values())):
                    raise IdentityError('Embedding token用量格式错误')
                usages.append(dict(usage))
        self.last_usage = usages or None
        return np.concatenate(batches)

    def encode(self, texts):
        """DenseIndex.build需要的文档编码接口。"""
        return self._encode(texts, self.config.document_prefix)

    def encode_queries(self, texts):
        return self._encode(texts, self.config.query_prefix)

    def query_encoder(self):
        parent = self
        class QueryEncoder:
            @property
            def spec(self): return parent.spec
            def encode(self, texts): return parent.encode_queries(texts)
        return QueryEncoder()


@dataclass(frozen=True)
class EmbeddingBackend:
    """共用索引/检索端口；本地模型由原入口显式加载后传入，此处不加载。"""
    document_encoder: object
    query_encoder: object

    def __post_init__(self):
        if self.document_encoder.spec != self.query_encoder.spec:
            raise IdentityError('文档与查询Embedding身份不一致')

    def build_index(self, items):
        return DenseIndex.build(items, self.document_encoder)

    def load_index(self, path: Path, items):
        return DenseIndex.load(path, items, self.document_encoder.spec)

    def retriever(self, index, top_k=20):
        return DenseRetriever(index, self.query_encoder, top_k=top_k)


def select_embedding_backend(name: str, *, local_backends: Mapping[str, EmbeddingBackend] | None = None,
                             remote: RemoteEmbeddingAdapter | None = None) -> EmbeddingBackend:
    """预留显式切换点，不修改当前Benchmark运行器，不作失败回退。"""
    if name == 'remote_openai':
        if not isinstance(remote, RemoteEmbeddingAdapter):
            raise ValueError('远程后端需要显式构造的Adapter')
        return EmbeddingBackend(remote, remote.query_encoder())
    if name not in ('bge_m3', 'qwen3_embedding_4b'):
        raise ValueError('未知Embedding后端')
    if local_backends is None or name not in local_backends:
        raise ValueError('本地后端须由原入口显式加载并传入；Qwen资产登记不代表已接入')
    backend = local_backends[name]
    if not isinstance(backend, EmbeddingBackend) or backend.document_encoder.spec.asset_id != name:
        raise IdentityError('本地Embedding后端名称与模型身份不一致')
    return backend
