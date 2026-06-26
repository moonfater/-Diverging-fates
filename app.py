import streamlit as st
from streamlit_agraph import agraph, Node, Edge, Config
import uuid
import copy
from openai import OpenAI

class ConversationNode:
    def __init__(self, user_msg="", ai_msg="", parent_id=None, node_type="normal"):
        self.id = str(uuid.uuid4())[:8]
        self.parent_id = parent_id
        self.children_ids = []
        self.user_msg = user_msg
        self.ai_msg = ai_msg
        self.node_type = node_type  # normal, ignored, blocked, merge
        self.ignored = False
        self.blocked = False
        self.merge_source_ids = []  # 被合并的节点id列表
        self.merge_summaries = {}   # {source_node_id: summary_text}
        self.merge_relation_net = ""  # 贯穿全分支的关系网总结

    def to_dict(self):
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "children_ids": self.children_ids,
            "user_msg": self.user_msg,
            "ai_msg": self.ai_msg,
            "node_type": self.node_type,
            "ignored": self.ignored,
            "blocked": self.blocked,
            "merge_source_ids": self.merge_source_ids,
            "merge_summaries": self.merge_summaries,
            "merge_relation_net": self.merge_relation_net,
        }

    @staticmethod
    def from_dict(d):
        node = ConversationNode()
        node.id = d["id"]
        node.parent_id = d["parent_id"]
        node.children_ids = d.get("children_ids", [])
        node.user_msg = d.get("user_msg", "")
        node.ai_msg = d.get("ai_msg", "")
        node.node_type = d.get("node_type", "normal")
        node.ignored = d.get("ignored", False)
        node.blocked = d.get("blocked", False)
        node.merge_source_ids = d.get("merge_source_ids", [])
        node.merge_summaries = d.get("merge_summaries", {})
        node.merge_relation_net = d.get("merge_relation_net", "")
        return node


class ConversationTree:
    def __init__(self):
        self.nodes = {}
        root = ConversationNode(user_msg="[开始]", ai_msg="[根节点]")
        root.node_type = "root"
        self.nodes[root.id] = root
        self.root_id = root.id

    def add_node(self, user_msg, ai_msg, parent_id):
        node = ConversationNode(user_msg=user_msg, ai_msg=ai_msg, parent_id=parent_id)
        self.nodes[node.id] = node
        self.nodes[parent_id].children_ids.append(node.id)
        return node

    def add_branch(self, parent_id, user_msg="", ai_msg=""):
        parent = self.nodes[parent_id]
        for cid in parent.children_ids:
            self.nodes[cid].blocked = True
        node = ConversationNode(user_msg=user_msg, ai_msg=ai_msg, parent_id=parent_id)
        self.nodes[node.id] = node
        self.nodes[parent_id].children_ids.append(node.id)
        return node

    def get_all_paths(self):
        paths = []
        def dfs(node_id, path):
            node = self.nodes[node_id]
            path.append(node_id)
            if not node.children_ids:
                paths.append(list(path))
            else:
                for cid in node.children_ids:
                    dfs(cid, path)
            path.pop()
        dfs(self.root_id, [])
        return paths

    def get_paths_through_nodes(self, selected_ids):
        all_paths = self.get_all_paths()
        result = []
        for p in all_paths:
            if all(sid in p for sid in selected_ids):
                result.append(p)
        return result

    def get_highlighted_nodes_and_edges(self, selected_ids):
        if not selected_ids:
            return set(), set()
        paths = self.get_paths_through_nodes(selected_ids)
        nodes = set()
        edges = set()
        for p in paths:
            for nid in p:
                nodes.add(nid)
            for i in range(len(p) - 1):
                edges.add((p[i], p[i + 1]))
        return nodes, edges

    def get_unique_path(self, selected_ids):
        paths = self.get_paths_through_nodes(selected_ids)
        if len(paths) == 1:
            return paths[0]
        return None

    def get_conversation_history(self, path):
        history = []
        for nid in path:
            node = self.nodes[nid]
            if node.node_type == "root":
                continue
            if node.ignored:
                continue
            if node.node_type == "merge":
                combined = node.merge_summaries.get("_combined", "")
                relation_prompt = "结合各分支总结整理出一条贯穿全分支的底层关系网作为主线解析"
                full_input = f"{combined}\n\n{relation_prompt}"
                history.append({"role": "user", "content": full_input})
                if node.merge_relation_net:
                    history.append({"role": "assistant", "content": node.merge_relation_net})
                continue
            if node.user_msg:
                history.append({"role": "user", "content": node.user_msg})
            if node.ai_msg:
                history.append({"role": "assistant", "content": node.ai_msg})
        return history

    def get_path_with_merge_rules(self, selected_ids):
        path = self.get_unique_path(selected_ids)
        if not path:
            return None
        result = []
        for nid in path:
            node = self.nodes[nid]
            if node.node_type == "merge":
                result.append(nid)
                skip_until = self._find_lca_of_merge(node)
                continue
            if self._is_merged_child(nid):
                continue
            result.append(nid)
        return result

    def _find_lca_of_merge(self, merge_node):
        if not merge_node.merge_source_ids:
            return merge_node.parent_id
        source_ids = merge_node.merge_source_ids
        paths_to_root = []
        for sid in source_ids:
            p = []
            current = sid
            while current:
                p.append(current)
                current = self.nodes[current].parent_id
            paths_to_root.append(set(p))
        common = paths_to_root[0]
        for ps in paths_to_root[1:]:
            common = common & ps
        for sid in source_ids:
            current = sid
            while current and current not in common:
                current = self.nodes[current].parent_id
            if current:
                return current
        return self.root_id

    def _is_merged_child(self, node_id):
        for nid, node in self.nodes.items():
            if node.node_type == "merge" and node_id in node.merge_source_ids:
                return True
        return False

    def toggle_ignore(self, node_id):
        if node_id in self.nodes and node_id != self.root_id:
            self.nodes[node_id].ignored = not self.nodes[node_id].ignored

    def toggle_block(self, node_id):
        if node_id in self.nodes and node_id != self.root_id:
            self.nodes[node_id].blocked = not self.nodes[node_id].blocked

    def find_lca(self, node_ids):
        if not node_ids:
            return self.root_id
        paths_to_root = []
        for nid in node_ids:
            p = []
            current = nid
            while current:
                p.append(current)
                current = self.nodes[current].parent_id
            paths_to_root.append(p)
        lca = self.root_id
        min_len = min(len(p) for p in paths_to_root)
        for i in range(1, min_len + 1):
            candidates = set()
            for p in paths_to_root:
                if i <= len(p):
                    candidates.add(p[-i])
            if len(candidates) == 1:
                lca = candidates.pop()
            else:
                break
        return lca

    def get_branch_summary_prompt(self, node_id, lca_id):
        path_from_lca = []
        current = node_id
        while current and current != lca_id:
            path_from_lca.append(current)
            current = self.nodes[current].parent_id
        path_from_lca.reverse()
        n = len(path_from_lca)
        conversation_text = ""
        for nid in path_from_lca:
            node = self.nodes[nid]
            if node.user_msg:
                conversation_text += f"用户: {node.user_msg}\n"
            if node.ai_msg:
                conversation_text += f"AI: {node.ai_msg}\n"
        prompt = f"该分支往前{n}个对话不能抹除的价值的一段详细总结（总结干了什么）：\n{conversation_text}"
        return prompt

    def merge_nodes(self, selected_ids, llm_client=None, model="gpt-3.5-turbo"):
        if len(selected_ids) < 2:
            return None
        lca_id = self.find_lca(selected_ids)
        summaries = {}
        combined_summaries = ""
        for sid in selected_ids:
            prompt = self.get_branch_summary_prompt(sid, lca_id)
            if llm_client:
                try:
                    resp = llm_client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    summary = resp.choices[0].message.content
                except Exception:
                    summary = f"[总结失败] 分支{sid[:6]}"
            else:
                summary = f"[模拟总结] 分支{sid[:6]}: 往前对话的简要概述"
            summaries[sid] = summary
            combined_summaries += summary + "\n\n"

        relation_prompt = f"结合各分支总结整理出一条贯穿全分支的底层关系网作为主线解析：\n{combined_summaries}"
        if llm_client:
            try:
                resp = llm_client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": relation_prompt}],
                )
                relation_net = resp.choices[0].message.content
            except Exception:
                relation_net = "[关系网总结失败]"
        else:
            relation_net = "[模拟关系网] 各分支之间的底层关联总结"

        merge_node = ConversationNode(
            user_msg="[合并节点]",
            ai_msg=relation_net,
            parent_id=lca_id,
            node_type="merge"
        )
        merge_node.merge_source_ids = list(selected_ids)
        merge_node.merge_summaries = {sid: summaries[sid] for sid in selected_ids}
        merge_node.merge_summaries["_combined"] = combined_summaries
        merge_node.merge_relation_net = relation_net
        self.nodes[merge_node.id] = merge_node
        self.nodes[lca_id].children_ids.append(merge_node.id)
        return merge_node

    def to_dict(self):
        return {
            "root_id": self.root_id,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
        }

    @staticmethod
    def from_dict(d):
        tree = ConversationTree.__new__(ConversationTree)
        tree.root_id = d["root_id"]
        tree.nodes = {}
        for nid, nd in d["nodes"].items():
            tree.nodes[nid] = ConversationNode.from_dict(nd)
        return tree


def init_session_state():
    if "tree" not in st.session_state:
        st.session_state.tree = ConversationTree()
        root = st.session_state.tree.nodes[st.session_state.tree.root_id]
        n1 = st.session_state.tree.add_node("你好", "你好！有什么可以帮你的？", root.id)
        n2 = st.session_state.tree.add_node("讲个故事", "从前有座山...", n1.id)
        n3 = st.session_state.tree.add_node("讲个笑话", "为什么程序员喜欢暗色模式？因为光会bug。", n1.id)


    if "selected_nodes" not in st.session_state:
        st.session_state.selected_nodes = []

    if "merge_candidates" not in st.session_state:
        st.session_state.merge_candidates = []

    if "merge_mode" not in st.session_state:
        st.session_state.merge_mode = False

    if "api_key" not in st.session_state:
        st.session_state.api_key = ""

    if "api_base" not in st.session_state:
        st.session_state.api_base = "https://api.deepseek.com"

    if "model_name" not in st.session_state:
        st.session_state.model_name = "deepseek-v4-flash"


def get_llm_client():
    if not st.session_state.api_key:
        return None
    try:
        return OpenAI(
            api_key=st.session_state.api_key,
            base_url=st.session_state.api_base,
        )
    except Exception:
        return None


def call_llm(messages, model=None):
    client = get_llm_client()
    if not client:
        return "[请先在侧边栏配置API Key] 模拟回复：这是一个模拟的AI回复。"
    if not model:
        model = st.session_state.model_name
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"[API调用失败: {str(e)}]"


def render_graph(tree, highlighted_nodes):
    nodes = []
    edges = []
    for nid, node in tree.nodes.items():
        label = node.user_msg[:12] if node.user_msg else nid[:6]
        if node.node_type == "root":
            label = "ROOT"
        elif node.node_type == "merge":
            label = f"[合并]{nid[:4]}"

        color = "#999999"
        if nid in highlighted_nodes:
            color = "#ff6600"
        if node.ignored:
            color = "#aaaaaa" if nid not in highlighted_nodes else "#cc8844"
        if node.blocked:
            color = "#ff4444" if nid not in highlighted_nodes else "#ff8844"
        if node.node_type == "merge":
            color = "#44aaff" if nid not in highlighted_nodes else "#66ccff"

        size = 25
        if nid in st.session_state.selected_nodes:
            size = 35

        nodes.append(Node(
            id=nid,
            label=label,
            color=color,
            size=size,
        ))

    for nid, node in tree.nodes.items():
        if node.parent_id and node.parent_id in tree.nodes:
            edge_color = "#cccccc"
            if (node.parent_id, nid) in highlighted_edges_set(tree, highlighted_nodes):
                edge_color = "#ff6600"
            edges.append(Edge(
                source=node.parent_id,
                target=nid,
                color=edge_color,
            ))

    config = Config(
        width=500,
        height=600,
        directed=True,
        physics=True,
        hierarchical=False,
    )
    return agraph(nodes=nodes, edges=edges, config=config)


def highlighted_edges_set(tree, highlighted_nodes):
    edges = set()
    for nid in highlighted_nodes:
        node = tree.nodes.get(nid)
        if node and node.parent_id and node.parent_id in highlighted_nodes:
            edges.add((node.parent_id, nid))
    return edges


def main():
    st.set_page_config(page_title="节点式AI对话", layout="wide")
    init_session_state()
    tree = st.session_state.tree

    with st.sidebar:
        st.header("API 配置")
        st.session_state.api_key = st.text_input("API Key", value=st.session_state.api_key, type="password")
        st.session_state.api_base = st.text_input("API Base URL", value=st.session_state.api_base)
        st.session_state.model_name = st.selectbox(
            "模型", ["deepseek-v4-flash", "deepseek-v4-pro"],
            index=["deepseek-v4-flash", "deepseek-v4-pro"].index(st.session_state.model_name) if st.session_state.model_name in ["deepseek-v4-flash", "deepseek-v4-pro"] else 0
        )

        st.divider()
        st.header("节点操作")

        mode = st.radio("操作模式", ["路径选择", "合并选择"], index=0 if not st.session_state.merge_mode else 1)
        st.session_state.merge_mode = (mode == "合并选择")

        if st.session_state.merge_mode:
            st.subheader("合并模式")
            st.write("点击节点图中的节点添加到合并候选，不受路径限制")
            st.write(f"合并候选: {len(st.session_state.merge_candidates)} 个")

            if st.session_state.merge_candidates:
                for sid in st.session_state.merge_candidates:
                    node = tree.nodes.get(sid)
                    if node:
                        label = node.user_msg[:20] if node.user_msg else sid[:8]
                        st.write(f"- {label} ({sid[:6]})")

                c1, c2 = st.columns(2)
                with c1:
                    if st.button("清除候选"):
                        st.session_state.merge_candidates = []
                        st.rerun()
                with c2:
                    if st.button("确认合并") and len(st.session_state.merge_candidates) >= 2:
                        merge_node = tree.merge_nodes(
                            st.session_state.merge_candidates,
                            llm_client=get_llm_client(),
                            model=st.session_state.model_name,
                        )
                        if merge_node:
                            st.session_state.merge_candidates = []
                            st.session_state.selected_nodes = [merge_node.id]
                            st.session_state.merge_mode = False
                            st.rerun()
            else:
                st.write("点击右侧节点图中的节点添加候选")
        else:
            st.write(f"已选节点: {len(st.session_state.selected_nodes)}")

            if st.session_state.selected_nodes:
                for sid in st.session_state.selected_nodes:
                    node = tree.nodes.get(sid)
                    if node:
                        label = node.user_msg[:20] if node.user_msg else sid[:8]
                        st.write(f"- {label} ({sid[:6]})")

                st.divider()
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("清除选择"):
                        st.session_state.selected_nodes = []
                        st.rerun()
                with col2:
                    if st.button("确认路径"):
                        st.rerun()

                st.subheader("节点操作")
                selected_id = st.selectbox(
                    "选择要操作的节点",
                    st.session_state.selected_nodes,
                    format_func=lambda x: f"{tree.nodes[x].user_msg[:20]} ({x[:6]})" if x in tree.nodes else x[:8]
                )

                if selected_id and selected_id in tree.nodes:
                    node = tree.nodes[selected_id]
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        if st.button("忽略", key="btn_ignore"):
                            tree.toggle_ignore(selected_id)
                            st.rerun()
                    with c2:
                        if st.button("阻断", key="btn_block"):
                            tree.toggle_block(selected_id)
                            st.rerun()
                    with c3:
                        if st.button("+新分支", key="btn_branch"):
                            new_node = tree.add_branch(selected_id, user_msg="", ai_msg="")
                            st.session_state.selected_nodes = [new_node.id]
                            st.rerun()
            else:
                st.write("点击右侧节点图中的节点开始选择")

        st.divider()
        st.header("树状态")
        all_paths = tree.get_all_paths()
        st.write(f"总路径数: {len(all_paths)}")
        st.write(f"总节点数: {len(tree.nodes)}")

        if st.button("🗑️ 新建对话", type="secondary"):
            st.session_state.tree = ConversationTree()
            st.session_state.selected_nodes = []
            st.rerun()

    col_chat, col_graph = st.columns([3, 2])

    with col_graph:
        st.subheader("节点图")

        if st.session_state.merge_mode:
            highlighted_nodes = set(st.session_state.merge_candidates)
        else:
            highlighted_nodes, highlighted_edges = tree.get_highlighted_nodes_and_edges(
                st.session_state.selected_nodes
            )

        clicked_node = render_graph(tree, highlighted_nodes)

        if clicked_node and clicked_node != tree.root_id:
            if st.session_state.merge_mode:
                if clicked_node in st.session_state.merge_candidates:
                    st.session_state.merge_candidates.remove(clicked_node)
                else:
                    if not tree._is_merged_child(clicked_node):
                        st.session_state.merge_candidates.append(clicked_node)
            else:
                if clicked_node in st.session_state.selected_nodes:
                    st.session_state.selected_nodes.remove(clicked_node)
                else:
                    if not tree._is_merged_child(clicked_node):
                        st.session_state.selected_nodes.append(clicked_node)

                if st.session_state.selected_nodes:
                    paths = tree.get_paths_through_nodes(st.session_state.selected_nodes)
                    if not paths:
                        st.session_state.selected_nodes.pop()

            st.rerun()

    with col_chat:
        st.subheader("对话区域")

        unique_path = tree.get_unique_path(st.session_state.selected_nodes)

        if unique_path and len(st.session_state.selected_nodes) >= 1:
            display_path = []
            for nid in unique_path:
                node = tree.nodes[nid]
                if node.node_type == "merge":
                    display_path.append(nid)
                    continue
                if tree._is_merged_child(nid):
                    continue
                display_path.append(nid)

            for nid in display_path:
                node = tree.nodes[nid]
                if node.node_type == "root":
                    continue
                if node.node_type == "merge":
                    combined = node.merge_summaries.get("_combined", "")
                    relation_prompt = "结合各分支总结整理出一条贯穿全分支的底层关系网作为主线解析"
                    st.chat_message("user").write(f"[合并输入 - 各分支总结]\n{combined}\n\n[合并输入 - 关系网提示]\n{relation_prompt}")
                    if node.merge_relation_net:
                        st.chat_message("assistant").write(node.merge_relation_net)
                    continue
                if not node.ignored:
                    if node.user_msg:
                        st.chat_message("user").write(node.user_msg)
                    if node.ai_msg:
                        st.chat_message("assistant").write(node.ai_msg)

            last_node_id = unique_path[-1]
            last_node = tree.nodes[last_node_id]

            if not last_node.blocked:
                user_input = st.chat_input("输入消息...", key=f"chat_input_{last_node_id}")
                if user_input:
                    ai_response = call_llm(
                        tree.get_conversation_history(unique_path) + [{"role": "user", "content": user_input}]
                    )
                    new_node = tree.add_node(user_input, ai_response, last_node_id)
                    st.session_state.selected_nodes = [new_node.id]
                    st.rerun()
            else:
                st.info("该节点已被阻断，无法继续对话。点击 +新分支 开启新分支。")

        elif len(st.session_state.selected_nodes) > 0:
            paths = tree.get_paths_through_nodes(st.session_state.selected_nodes)
            st.info(f"当前有 {len(paths)} 条可能路径，请继续选择节点缩小范围。")
            for i, p in enumerate(paths[:5]):
                labels = []
                for nid in p:
                    node = tree.nodes[nid]
                    l = node.user_msg[:15] if node.user_msg else nid[:6]
                    if node.node_type == "root":
                        l = "ROOT"
                    labels.append(l)
                st.write(f"路径{i+1}: {' → '.join(labels)}")

        else:
            st.info("👋 在下方输入消息开始新对话，或在右侧节点图中点击节点选择路径。")
            user_input = st.chat_input("输入消息开始新对话...", key="chat_input_root")
            if user_input:
                ai_response = call_llm([{"role": "user", "content": user_input}])
                new_node = tree.add_node(user_input, ai_response, tree.root_id)
                st.session_state.selected_nodes = [new_node.id]
                st.rerun()


if __name__ == "__main__":
    main()