"""
MIRIX 代理服务器 - 为任何 OpenAI 兼容客户端添加记忆功能

使用方法：
1. 启动代理：python mirix_proxy.py
2. 在 cherryStudio 中设置 API 地址为：http://localhost:8532/v1
3. API Key 使用你的千问 API Key
"""
import os
import json
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from mirix import MirixClient
import uvicorn
import asyncio

# 配置
PROXY_PORT = 8532  # 代理服务器端口（避免与 MIRIX 8531 冲突）
MIRIX_BASE_URL = "http://localhost:8531"
QWEN_BASE_URL = os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
QWEN_API_KEY = os.getenv("OPENAI_API_KEY")  # 从环境变量获取千问 API Key

# 用户配置
DEFAULT_USER_ID = "user-ef1e8c32"  # 你的 User ID
ENABLE_MEMORY = True  # 是否启用记忆功能
MEMORY_LIMIT = 5  # 检索记忆的数量

# 初始化 FastAPI
app = FastAPI(title="MIRIX Proxy", version="1.0.0")

# 添加 CORS 支持
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化 MIRIX 客户端（全局单例）
try:
    mirix_client = MirixClient(base_url=MIRIX_BASE_URL)
    print(f"✅ MIRIX 客户端连接成功: {MIRIX_BASE_URL}")

    # 初始化 Meta Agent（必须在使用记忆功能前完成）
    print("⚙️  正在初始化 Meta Agent...")
    mirix_client.initialize_meta_agent(
        config={
            "llm_config": {
                "model": "qwen-plus",
                "model_endpoint_type": "openai",
                "model_endpoint": QWEN_BASE_URL,
                "context_window": 131072,
            },
            "build_embeddings_for_memory": True,
            "embedding_config": {
                "embedding_model": "text-embedding-v3",
                "embedding_endpoint": QWEN_BASE_URL,
                "embedding_endpoint_type": "openai",
                "embedding_dim": 1024,
            },
            "meta_agent_config": {
                "agents": [
                    "core_memory_agent",
                    "semantic_memory_agent",
                    "episodic_memory_agent",
                ],
                "memory": {
                    "core": [
                        {"label": "human", "value": ""},
                        {"label": "persona", "value": "我是一个智能助手，拥有长期记忆能力。"},
                    ],
                },
            },
        }
    )
    print("✅ Meta Agent 初始化成功")
except Exception as e:
    print(f"❌ MIRIX 客户端初始化失败: {e}")
    mirix_client = None


def get_user_id_from_request(request: Request) -> str:
    """从请求中提取用户 ID（可以从 header 或使用默认值）"""
    # 尝试从自定义 header 获取
    user_id = request.headers.get("X-User-ID")
    if user_id:
        return user_id

    # 使用默认用户 ID
    return DEFAULT_USER_ID


async def retrieve_memories(user_id: str, messages: List[Dict[str, Any]]) -> Optional[str]:
    """从 MIRIX 检索相关记忆"""
    if not ENABLE_MEMORY or not mirix_client:
        return None

    try:
        # 获取最后一条用户消息
        user_messages = [msg for msg in messages if msg.get("role") == "user"]
        if not user_messages:
            return None

        last_message = user_messages[-1]["content"]

        # 从 MIRIX 检索记忆
        print(f"   🔍 正在检索记忆... (query: {last_message[:50]}...)")
        result = mirix_client.retrieve_with_conversation(
            user_id=user_id,
            messages=[{"role": "user", "content": [{"type": "text", "text": last_message}]}],
            limit=MEMORY_LIMIT,
        )

        print(f"   📊 检索结果: {type(result)}")
        print(f"      完整结果: {json.dumps(result, ensure_ascii=False, indent=2)[:1000]}...")
        print(f"      - success: {result.get('success', False)}")
        print(f"      - topics: {result.get('topics', [])}")
        print(f"      - temporal: {result.get('temporal_expression', '')}")

        # 提取实际的记忆内容
        memories = result.get('memories', {})
        if not memories:
            print(f"   ⚠️  未检索到记忆")
            return None

        # 将所有类型的记忆合并为一个列表
        all_memories = []
        for memory_type, memory_data in memories.items():
            # 处理嵌套结构：{"total_count": 4, "recent": [...]}
            if isinstance(memory_data, dict) and "recent" in memory_data:
                memory_list = memory_data["recent"]
                total = memory_data.get("total_count", len(memory_list))
                print(f"      - {memory_type}: {len(memory_list)} 条 (共 {total} 条)")
                all_memories.extend(memory_list)
            # 处理直接列表结构：[...]
            elif isinstance(memory_data, list):
                print(f"      - {memory_type}: {len(memory_data)} 条")
                all_memories.extend(memory_data)

        if not all_memories:
            print(f"   ⚠️  未检索到记忆内容")
            return None

        print(f"   🧠 找到 {len(all_memories)} 条记忆")

        # 格式化记忆为文本
        memory_text = "\n\n📚 相关历史记忆：\n"
        for i, mem in enumerate(all_memories[:5], 1):  # 取前5条
            # 打印完整的记忆对象以调试
            print(f"      原始记忆{i} (type={type(mem)}): {str(mem)[:200]}...")

            # 提取记忆内容
            if isinstance(mem, dict):
                # 优先使用 summary，其次是 details、text、content 等字段
                mem_str = (
                    mem.get('summary', '') or
                    mem.get('details', '') or
                    mem.get('text', '') or
                    mem.get('content', '') or
                    mem.get('description', '') or
                    mem.get('memory', '') or
                    str(mem)
                )
            else:
                mem_str = str(mem)

            memory_text += f"{i}. {mem_str}\n"
            print(f"      格式化记忆{i}: {mem_str[:200]}...")

        return memory_text
    except Exception as e:
        print(f"⚠️  检索记忆失败: {e}")
        return None


async def save_to_memory(user_id: str, messages: List[Dict[str, Any]], assistant_reply: str):
    """保存对话到 MIRIX 记忆系统"""
    if not ENABLE_MEMORY or not mirix_client:
        print(f"   ⚠️  记忆功能未启用")
        return

    try:
        # 获取最后一条用户消息
        user_messages = [msg for msg in messages if msg.get("role") == "user"]
        if not user_messages:
            print(f"   ⚠️  未找到用户消息，跳过保存")
            return

        last_message = user_messages[-1]["content"]

        print(f"   💾 正在保存对话到记忆系统...")
        print(f"      用户: {last_message[:50]}...")
        print(f"      助手: {assistant_reply[:50]}...")

        # 保存到 MIRIX
        mirix_client.add(
            user_id=user_id,
            messages=[
                {"role": "user", "content": [{"type": "text", "text": last_message}]},
                {"role": "assistant", "content": [{"type": "text", "text": assistant_reply}]},
            ],
        )
        print(f"   ✅ 对话已保存到记忆系统 (user: {user_id})")
    except Exception as e:
        print(f"   ⚠️  保存记忆失败: {e}")
        import traceback
        traceback.print_exc()


def inject_memory_to_messages(messages: List[Dict[str, Any]], memory_text: Optional[str]) -> List[Dict[str, Any]]:
    """将记忆注入到消息列表中"""
    if not memory_text:
        return messages

    # 复制消息列表
    enhanced_messages = messages.copy()

    # 查找系统消息
    system_msg_idx = None
    for i, msg in enumerate(enhanced_messages):
        if msg.get("role") == "system":
            system_msg_idx = i
            break

    if system_msg_idx is not None:
        # 如果有系统消息，追加记忆
        enhanced_messages[system_msg_idx]["content"] += memory_text
    else:
        # 如果没有系统消息，在开头插入
        enhanced_messages.insert(0, {
            "role": "system",
            "content": f"你是一个智能助手，拥有长期记忆能力。{memory_text}"
        })

    return enhanced_messages


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """OpenAI 兼容的聊天接口（增强版，带记忆功能）"""
    try:
        # 解析请求
        body = await request.json()
        messages = body.get("messages", [])
        stream = body.get("stream", False)

        # 获取 API Key（从 Authorization header）
        auth_header = request.headers.get("Authorization", "")
        api_key = auth_header.replace("Bearer ", "") if auth_header.startswith("Bearer ") else None

        if not api_key:
            # 尝试从环境变量获取
            api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise HTTPException(status_code=401, detail="API Key is required")

        # 获取用户 ID
        user_id = get_user_id_from_request(request)
        print(f"\n{'='*60}")
        print(f"📨 收到请求 (user: {user_id})")
        print(f"   消息数: {len(messages)}")
        print(f"   流式: {stream}")

        # 检索记忆
        memory_text = await retrieve_memories(user_id, messages)
        if memory_text:
            print(f"   🧠 检索到记忆")

        # 注入记忆到消息
        enhanced_messages = inject_memory_to_messages(messages, memory_text)

        # 打印发送给 LLM 的完整消息
        print(f"\n   📤 发送给 LLM 的消息:")
        for i, msg in enumerate(enhanced_messages, 1):
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            content_preview = content[:200] if len(content) > 200 else content
            print(f"      [{i}] {role}: {content_preview}...")
            if len(content) > 200:
                print(f"          (总长度: {len(content)} 字符)")
        print()

        # 更新请求体
        enhanced_body = body.copy()
        enhanced_body["messages"] = enhanced_messages

        # 创建千问客户端
        qwen_client = OpenAI(
            api_key=api_key,
            base_url=QWEN_BASE_URL,
        )

        # 调用千问 API
        if stream:
            # 流式响应
            return StreamingResponse(
                stream_response(qwen_client, enhanced_body, user_id, messages),
                media_type="text/event-stream"
            )
        else:
            # 非流式响应
            response = qwen_client.chat.completions.create(**enhanced_body)

            # 保存到记忆
            assistant_reply = response.choices[0].message.content
            await save_to_memory(user_id, messages, assistant_reply)

            print(f"✅ 请求完成")
            print(f"{'='*60}\n")

            return JSONResponse(content=response.model_dump())

    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


async def stream_response(qwen_client: OpenAI, body: dict, user_id: str, original_messages: List[Dict]):
    """流式响应生成器"""
    try:
        accumulated_content = ""

        # 调用千问 API（流式）
        stream = qwen_client.chat.completions.create(**body)

        for chunk in stream:
            # 累积内容（用于保存记忆）
            if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta.content:
                accumulated_content += chunk.choices[0].delta.content

            # 转发给客户端
            yield f"data: {json.dumps(chunk.model_dump())}\n\n"

        # 流式结束标记
        yield "data: [DONE]\n\n"

        # 保存完整对话到记忆
        if accumulated_content:
            await save_to_memory(user_id, original_messages, accumulated_content)

        print(f"✅ 流式请求完成")
        print(f"{'='*60}\n")

    except Exception as e:
        print(f"❌ 流式响应错误: {e}")
        yield f"data: {json.dumps({'error': str(e)})}\n\n"


@app.get("/v1/models")
async def list_models():
    """列出可用模型（兼容性端点）"""
    return {
        "object": "list",
        "data": [
            {
                "id": "qwen-plus",
                "object": "model",
                "created": 1234567890,
                "owned_by": "qwen"
            }
        ]
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    mirix_status = "connected" if mirix_client else "disconnected"
    return {
        "status": "ok",
        "proxy_port": PROXY_PORT,
        "mirix_status": mirix_status,
        "mirix_url": MIRIX_BASE_URL,
        "memory_enabled": ENABLE_MEMORY,
    }


@app.get("/")
async def root():
    """根路径"""
    return {
        "name": "MIRIX Proxy",
        "version": "1.0.0",
        "description": "OpenAI-compatible proxy with MIRIX memory system",
        "endpoints": {
            "chat": "/v1/chat/completions",
            "models": "/v1/models",
            "health": "/health"
        },
        "usage": {
            "api_url": f"http://localhost:{PROXY_PORT}/v1",
            "example": "Set this URL in your OpenAI-compatible client (e.g., cherryStudio)"
        }
    }


if __name__ == "__main__":
    print("=" * 70)
    print("  🚀 MIRIX 代理服务器")
    print("=" * 70)
    print(f"\n代理地址: http://localhost:{PROXY_PORT}/v1")
    print(f"MIRIX 后端: {MIRIX_BASE_URL}")
    print(f"千问 API: {QWEN_BASE_URL}")
    print(f"默认用户: {DEFAULT_USER_ID}")
    print(f"记忆功能: {'✅ 启用' if ENABLE_MEMORY else '❌ 禁用'}")
    print(f"\n📝 在 cherryStudio 中设置：")
    print(f"   API 地址: http://localhost:{PROXY_PORT}/v1")
    print(f"   API Key: <你的千问 API Key>")
    print(f"   模型: qwen-plus")
    print("\n" + "=" * 70 + "\n")

    uvicorn.run(app, host="0.0.0.0", port=PROXY_PORT, log_level="warning")
