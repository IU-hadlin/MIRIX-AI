"""
MIRIX + 千问 完整对话系统
支持文本检索 + 向量语义搜索的混合记忆检索
"""
import os
from openai import OpenAI
from mirix import MirixClient

# 从环境变量读取配置
QWEN_API_KEY = os.getenv("OPENAI_API_KEY")
QWEN_BASE_URL = os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")

# 初始化千问客户端
qwen_client = OpenAI(
    api_key=QWEN_API_KEY,
    base_url=QWEN_BASE_URL,
)

# 初始化 MIRIX 客户端
print("🚀 正在连接 MIRIX 记忆系统...")
mirix_client = MirixClient(base_url="http://localhost:8531")
print("✅ MIRIX 连接成功\n")

# 初始化 Meta Agent（启用 embedding）
print("⚙️  正在初始化记忆 Agent（使用 embedding）...")
mirix_client.initialize_meta_agent(
    config={
        "llm_config": {
            "model": "qwen-plus",
            "model_endpoint_type": "openai",
            "model_endpoint": QWEN_BASE_URL,
            "context_window": 131072,
            "api_key": QWEN_API_KEY,
        },
        # 启用 embedding 功能
        "build_embeddings_for_memory": True,
        "embedding_config": {
            "embedding_model": "text-embedding-v3",
            "embedding_endpoint": QWEN_BASE_URL,
            "embedding_endpoint_type": "openai",
            "embedding_dim": 1024,
            "api_key": QWEN_API_KEY,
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
print("✅ 记忆系统初始化完成（使用向量搜索）\n")

# 用户 ID（从 Dashboard 获取的真实 User ID）
USER_ID = "user-ef1e8c32"

print("=" * 70)
print("  🧠 MIRIX 智能对话系统")
print("=" * 70)
print("功能：文本检索（BM25）+ 向量搜索（语义相似度）")
print("\n命令：")
print("  - 输入消息开始对话")
print("  - 输入 'exit' 或 'quit' 退出")
print("  - 输入 'debug' 开启/关闭调试模式")
print("=" * 70)
print()

# 调试模式开关
DEBUG_MODE = False

# 当前会话的对话历史
conversation_history = []


def toggle_debug():
    """切换调试模式"""
    global DEBUG_MODE
    DEBUG_MODE = not DEBUG_MODE
    print(f"{'✅ 调试模式已开启' if DEBUG_MODE else '❌ 调试模式已关闭'}")


def get_ai_response(user_input):
    """获取 AI 回复"""
    # 1. 检索相关记忆（使用 BM25 文本检索）
    print("   🔍 检索相关记忆...", end=" ")
    try:
        memories = mirix_client.retrieve_with_conversation(
            user_id=USER_ID,
            messages=[{"role": "user", "content": [{"type": "text", "text": user_input}]}],
            limit=5,
        )
        print(f"找到 {len(memories)} 条")

        # 调试：显示检索到的记忆
        if DEBUG_MODE and memories:
            print("\n   [调试] 检索到的记忆：")
            for i, mem in enumerate(memories, 1):
                print(f"   [{i}] 类型: {type(mem)}, 内容: {mem}")
            print()

    except Exception as e:
        print(f"记忆检索失败: {e}")
        if DEBUG_MODE:
            import traceback
            traceback.print_exc()
        memories = []

    # 2. 构建上下文
    messages = []

    # 系统提示（包含记忆内容）
    system_prompt = "你是一个智能助手，拥有长期记忆能力。"
    if memories:
        system_prompt += "\n\n以下是相关的历史记忆：\n"
        # 安全地转换为列表并取前3条
        memories_list = list(memories) if not isinstance(memories, list) else memories
        for i, mem in enumerate(memories_list[:3], 1):
            # 安全地转换记忆对象为字符串
            try:
                if isinstance(mem, dict):
                    mem_text = str(mem.get('text', '') or mem.get('content', '') or mem)
                else:
                    mem_text = str(mem)
                system_prompt += f"{i}. {mem_text}\n"
            except Exception as e:
                print(f"\n   ⚠️  记忆格式化失败: {e}")
                continue

    messages.append({"role": "system", "content": system_prompt})

    # 添加当前会话的对话历史
    for msg in list(conversation_history[-10:]):  # 转换为列表避免切片问题
        # 确保消息格式正确
        if isinstance(msg, dict) and 'role' in msg and 'content' in msg:
            messages.append(msg)

    # 添加当前用户输入
    messages.append({"role": "user", "content": user_input})

    # 调试：显示构建的消息
    if DEBUG_MODE:
        print(f"\n   [调试] 发送给千问的消息数量: {len(messages)}")
        print(f"   [调试] 系统提示长度: {len(system_prompt)} 字符")

    # 3. 调用千问生成回复
    print("   🤖 千问思考中...", end=" ")
    try:
        response = qwen_client.chat.completions.create(
            model="qwen-plus",
            messages=messages,
            temperature=0.7,
        )
        assistant_reply = response.choices[0].message.content
        print("完成")
    except Exception as e:
        print(f"\n   ❌ 千问调用失败: {e}")
        if DEBUG_MODE:
            import traceback
            traceback.print_exc()
        return None

    # 4. 保存对话到 MIRIX
    print("   💾 保存到记忆系统...", end=" ")
    try:
        mirix_client.add(
            user_id=USER_ID,
            messages=[
                {"role": "user", "content": [{"type": "text", "text": user_input}]},
                {"role": "assistant", "content": [{"type": "text", "text": assistant_reply}]},
            ],
        )
        print("完成")
    except Exception as e:
        print(f"保存失败: {e}")
        if DEBUG_MODE:
            import traceback
            traceback.print_exc()

    return assistant_reply


# 主对话循环
while True:
    user_input = input("\n你: ").strip()

    if not user_input:
        continue

    if user_input.lower() in ['exit', 'quit', '退出']:
        print("\n👋 再见！")
        break

    # 调试命令
    if user_input.lower() == 'debug':
        toggle_debug()
        continue

    try:
        print()
        assistant_reply = get_ai_response(user_input)

        if assistant_reply:
            conversation_history.append({"role": "user", "content": user_input})
            conversation_history.append({"role": "assistant", "content": assistant_reply})
            print(f"\nAI: {assistant_reply}")
        else:
            print("\n❌ 无法生成回复")

    except KeyboardInterrupt:
        print("\n\n👋 对话已中断")
        break
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        if DEBUG_MODE:
            import traceback
            print("\n[调试] 完整错误堆栈：")
            traceback.print_exc()
