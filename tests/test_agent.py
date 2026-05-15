from config import CONFIG
from agents.tools import (
    read_file_tool,
    write_file_tool,
    get_repo_structure_tool,
    get_repo_basic_info_tool,
    get_repo_commit_info_tool,
    code_file_analysis_tool,
)

from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, END
from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    ToolMessage,
    HumanMessage,
)
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated, Sequence, Literal, Dict, Any
from contextlib import redirect_stdout
from datetime import datetime
import json
import os
import io


class AgentState(TypedDict):
    """The state of the agent."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    repo_path: str
    wiki_path: str


class WikiAgent:
    def __init__(self, repo_path: str, wiki_path: str):
        self.llm = CONFIG.get_llm()
        self.repo_path = repo_path
        self.wiki_path = wiki_path
        self.memory = InMemorySaver()
        tools = [
            read_file_tool,
            write_file_tool,
            get_repo_structure_tool,
            get_repo_basic_info_tool,
            get_repo_commit_info_tool,
            code_file_analysis_tool,
        ]
        self.llm_with_tools = self.llm.bind_tools(tools, parallel_tool_calls=False)
        self.tools = tools
        self.tool_executor = ToolNode(tools)
        self.app = self._build_app()

    def _build_app(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("tools", self.tool_executor)
        workflow.set_entry_point("agent")
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",
                "end": END,
            },
        )
        workflow.add_edge("tools", "agent")
        return workflow.compile(checkpointer=self.memory)

    def _should_continue(self, state: AgentState) -> str:
        """Determine whether the agent should continue or end.

        Args:
            state (AgentState): The current state of the agent.

        Returns:
            str: "continue" if the agent should continue, "end" if it should stop.
        """
        messages = state["messages"]
        last_message = messages[-1]
        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return "end"
        else:
            return "continue"

    def _agent_node(self, state: AgentState) -> AgentState:
        """Call the language model with the current state.

        Args:
            state (AgentState): The current state of the agent.

        Returns:
            AgentState: The updated state of the agent after calling the model.
        """
        system_prompt = SystemMessage(
            content="You are a helpful assistant that generates wiki files for a code repository using available tools."
        )
        response = self.llm_with_tools.invoke([system_prompt] + state["messages"])
        return {"messages": [response]}

    def _write_log(self, file_name: str, message):
        """Write a log message to a file.

        Args:
            message: The log message to write (can be a message object or string).
        """
        f = io.StringIO()
        with redirect_stdout(f):
            if hasattr(message, "pretty_print"):
                message.pretty_print()
            else:
                print(message)
        pretty_output = f.getvalue()
        dir_name = "./.logs"
        if not os.path.exists(dir_name):
            os.makedirs(dir_name)
        log_file_name = os.path.join(dir_name, f"{file_name}.log")
        with open(log_file_name, "a") as log_file:
            log_file.write(pretty_output + "\n\n")

    def _print_stream(self, stream):
        file_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        for s in stream:
            message = s["messages"][-1]
            self._write_log(file_name, message)
            if isinstance(message, tuple):
                print(message)
            else:
                message.pretty_print()

    def generate(self):
        # Start the wiki generation process
        init_message = HumanMessage(
            content=f"""
Generate wiki files for the repository located at {self.repo_path} and save them to {self.wiki_path}. Use the tools available to gather information about the repository, analyze code files, and write the necessary wiki documentation. Make sure to structure the wiki files appropriately and cover all relevant aspects of the repository.
            """
        )
        initial_state = AgentState(
            messages=[init_message],
            repo_path=self.repo_path,
            wiki_path=self.wiki_path,
        )
        self._print_stream(
            self.app.stream(
                initial_state,
                stream_mode="values",
                config={
                    "configurable": {"thread_id": "wiki-generation-thread"},
                    "recursion_limit": 100,
                },
            )
        )

    def save(self):
        # Save the generated wiki files to the vector database
        pass

    def ask(self, query: str):
        # Start the question answering process
        pass


# ========== 1. RepoInfoAgent ==========
class RepoInfoAgent:
    def __init__(self, llm, tools):
        self.llm = llm.bind_tools(tools, parallel_tool_calls=False)
        self.tools = tools
        self.tool_executor = ToolNode(tools)
        self.memory = InMemorySaver()
        self.app = self._build_app()

    def _build_app(self):
        """Build the agent workflow graph."""
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("tools", self.tool_executor)
        workflow.set_entry_point("agent")
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",
                "end": END,
            },
        )
        workflow.add_edge("tools", "agent")
        return workflow.compile(checkpointer=self.memory)

    def _should_continue(self, state: AgentState) -> str:
        """Determine whether to continue or end."""
        messages = state["messages"]
        last_message = messages[-1]
        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return "end"
        else:
            return "continue"

    def _agent_node(self, state: AgentState) -> AgentState:
        """Call LLM with current state."""
        system_prompt = SystemMessage(
            content="""You are a repository information collector. Your task is to:
                    1. Extract repository basic information (name, description, main language)
                    2. Get directory structure (main directories only, skip common directories like node_modules, .git, __pycache__, etc.)
                    3. Retrieve the latest 10 commit records

                    Use the available tools to gather this information and format the output as JSON with the following structure:
                    {
                        "repo_name": "string",
                        "description": "string",
                        "main_language": "string",
                        "structure": ["list", "of", "main", "directories"],
                        "commits": [
                            {
                                "sha": "commit_hash",
                                "message": "commit_message",
                                "author": "author_name",
                                "date": "commit_date"
                            }
                        ]
                    }
                    """
        )
        response = self.llm.invoke([system_prompt] + state["messages"])
        return {"messages": [response]}

    def run(self, repo_path: str, owner: str = None, repo_name: str = None) -> dict:
        """Collect repository information.

        Args:
            repo_path (str): Local path to the repository
            owner (str, optional): Repository owner (for remote info)
            repo_name (str, optional): Repository name (for remote info)

        Returns:
            dict: Repository information in structured format
        """
        # Construct the initial message
        if owner and repo_name:
            prompt = f"""
                    Collect comprehensive information about the repository:
                    - Local path: {repo_path}
                    - Remote: {owner}/{repo_name}

                    Tasks:
                    1. Use get_repo_basic_info_tool to get basic repository information (name, description, language)
                    2. Use get_repo_structure_tool to get the directory structure (filter out unnecessary directories)
                    3. Use get_repo_commit_info_tool to get the latest 10 commits

                    Please execute these tasks step by step and provide the final result in the JSON format specified in the system prompt.
                    """
        else:
            prompt = f"""
                    Collect comprehensive information about the local repository at: {repo_path}

                    Tasks:
                    1. Use get_repo_structure_tool to get the directory structure (filter out common build/cache directories)
                    2. Extract the repository name from the path
                    3. If possible, infer the main programming language from file extensions

                    Provide the result in JSON format. For commits, if remote info is not available, set commits to an empty array.
                    """

        initial_state = AgentState(
            messages=[HumanMessage(content=prompt)],
            repo_path=repo_path,
            wiki_path="",  # Not needed for this agent
        )

        # Run the agent workflow
        final_state = None
        for state in self.app.stream(
            initial_state,
            stream_mode="values",
            config={
                "configurable": {
                    "thread_id": f"repo-info-{datetime.now().timestamp()}"
                },
                "recursion_limit": 50,
            },
        ):
            final_state = state

        # Extract the result from the final message
        if final_state:
            last_message = final_state["messages"][-1]
            if hasattr(last_message, "content"):
                try:
                    # Try to parse JSON from the content
                    content = last_message.content
                    # Find JSON block in the content
                    import re

                    json_match = re.search(r"\{[\s\S]*\}", content)
                    if json_match:
                        result = json.loads(json_match.group())
                        return result
                    else:
                        # Return a default structure if parsing fails
                        return {
                            "repo_name": os.path.basename(repo_path),
                            "description": "Unable to extract description",
                            "main_language": "Unknown",
                            "structure": [],
                            "commits": [],
                            "raw_output": content,
                        }
                except json.JSONDecodeError as e:
                    print(f"Failed to parse JSON from agent output: {e}")
                    return {
                        "repo_name": os.path.basename(repo_path),
                        "description": "JSON parse error",
                        "main_language": "Unknown",
                        "structure": [],
                        "commits": [],
                        "error": str(e),
                        "raw_output": last_message.content,
                    }

        # Fallback if no result
        return {
            "repo_name": os.path.basename(repo_path),
            "description": "No information collected",
            "main_language": "Unknown",
            "structure": [],
            "commits": [],
        }


# ========== RepoInfoAgentTest ==========
def RepoInfoAgentTest():
    # 本地仓库
    llm = CONFIG.get_llm()
    tools = [
        get_repo_structure_tool,
        get_repo_basic_info_tool,
        get_repo_commit_info_tool,
    ]
    agent = RepoInfoAgent(llm, tools)

    repo_info = agent.run(
        repo_path="/mnt/zhongjf25/workspace/code-atlas/.repos/facebook_zstd",
        owner="facebook",
        repo_name="zstd",
    )

    # repo_info = agent.run(repo_path="/mnt/zhongjf25/workspace/code-atlas/.repos/facebook_zstd")

    print(json.dumps(repo_info, indent=2))


# RepoInfoAgentTest()
# ========== RepoInfoAgentTest ==========


# ========== 2. CodeAnalysisAgent ==========

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple
import copy


class CodeAnalysisAgent:
    def __init__(self, llm, tools):
        self.llm = llm.bind_tools(tools, parallel_tool_calls=False)
        self.tools = tools
        self.tool_executor = ToolNode(tools)
        self.memory = InMemorySaver()
        self.app = self._build_app()

    def _build_app(self):
        """Build the agent workflow graph."""
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("tools", self.tool_executor)
        workflow.set_entry_point("agent")
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",
                "end": END,
            },
        )
        workflow.add_edge("tools", "agent")
        return workflow.compile(checkpointer=self.memory)

    def _should_continue(self, state: AgentState) -> str:
        """Determine whether to continue or end."""
        messages = state["messages"]
        last_message = messages[-1]
        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return "end"
        else:
            return "continue"

    def _agent_node(self, state: AgentState) -> AgentState:
        """Call LLM with current state."""
        system_prompt = SystemMessage(
            content="""You are a code analysis expert. Your task is to analyze code files efficiently.

                        IMPORTANT RULES:
                        1. Call code_file_analysis_tool ONLY ONCE per file
                        2. After analyzing all files, return results immediately in JSON format
                        3. Do NOT repeat tool calls if you already have the results

                        For each file, extract:
                        - Main functions/classes with signatures
                        - Dependencies and imports
                        - Complexity score (1-10)
                        - Lines of code

                        Return results in this exact JSON structure:
                        {
                            "files": {
                                "file_path": {
                                    "language": "string",
                                    "functions": [{"name": "...", "signature": "...", "line_start": 0, "line_end": 0}],
                                    "classes": [{"name": "...", "methods": [], "line_start": 0, "line_end": 0}],
                                    "imports": [],
                                    "complexity_score": 5,
                                    "lines_of_code": 100,
                                    "summary": "Brief description"
                                }
                            }
                        }

                        Do NOT include any text outside the JSON structure.
                    """
        )
        response = self.llm.invoke([system_prompt] + state["messages"])
        return {"messages": [response]}

    def _create_batch_agent(self):
        """Create a new agent instance for parallel batch processing.

        This is necessary because each batch needs its own memory/state.
        """
        batch_memory = InMemorySaver()
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("tools", self.tool_executor)
        workflow.set_entry_point("agent")
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",
                "end": END,
            },
        )
        workflow.add_edge("tools", "agent")
        return workflow.compile(checkpointer=batch_memory)

    def _analyze_single_file_with_agent(
        self, file_path: str, batch_num: int, file_num: int
    ) -> Tuple[str, dict]:
        """Analyze a single file using a fresh LLM agent instance.

        Args:
            file_path (str): Path to the file to analyze
            batch_num (int): Batch number for logging
            file_num (int): File number within batch for logging

        Returns:
            Tuple[str, dict]: (file_path, analysis_result)
        """
        # Create a fresh agent for each file to avoid context accumulation
        file_agent = self._create_batch_agent()

        # Prepare the prompt for this single file
        prompt = f"""
                    Analyze the following code file:

                    File to analyze: {file_path}

                    Tasks:
                    1. Use code_file_analysis_tool with the file path AS IS
                    2. Extract the analysis information as specified in the system prompt
                    3. Calculate a complexity score based on the analysis results

                    Return the result in this exact JSON format:
                    {{
                        "language": "...",
                        "functions": [...],
                        "classes": [...],
                        "imports": [...],
                        "complexity_score": 5,
                        "lines_of_code": 100,
                        "summary": "Brief description"
                    }}

                    Important: 
                    - Call code_file_analysis_tool for this file
                    - Return results in the exact JSON format above
                    - Do NOT add extra text outside the JSON structure
                """

        initial_state = AgentState(
            messages=[HumanMessage(content=prompt)],
            repo_path="",
            wiki_path="",
        )

        # Run the file agent workflow
        final_state = None
        try:
            for state in file_agent.stream(
                initial_state,
                stream_mode="values",
                config={
                    "configurable": {
                        "thread_id": f"file-analysis-{batch_num}-{file_num}-{datetime.now().timestamp()}"
                    },
                    "recursion_limit": 50,  # Reduced for single file
                },
            ):
                final_state = state

            # Extract results from final state
            if final_state:
                last_message = final_state["messages"][-1]
                if hasattr(last_message, "content"):
                    try:
                        content = last_message.content
                        import re

                        # Try to extract JSON
                        json_code_block = re.search(
                            r"```json\s*([\s\S]*?)\s*```", content
                        )
                        if json_code_block:
                            json_str = json_code_block.group(1)
                        else:
                            json_match = re.search(r"\{[\s\S]*\}", content)
                            if json_match:
                                json_str = json_match.group()
                            else:
                                json_str = None

                        if json_str:
                            # Clean and parse
                            json_str = re.sub(
                                r",(\s*[}\]])", r"\1", json_str
                            )  # Remove trailing commas
                            result = json.loads(json_str)
                            print(
                                f"    [Batch {batch_num}] ✓ {os.path.basename(file_path)}"
                            )
                            return file_path, result
                    except json.JSONDecodeError as e:
                        print(
                            f"    [Batch {batch_num}] ✗ {os.path.basename(file_path)}: JSON parse error"
                        )
                        return file_path, {
                            "error": f"JSON parse error: {e}",
                            "raw_output": last_message.content[:500],
                        }

            # If no valid result
            print(
                f"    [Batch {batch_num}] ✗ {os.path.basename(file_path)}: No valid result"
            )
            return file_path, {
                "error": "No valid result from agent",
            }

        except Exception as e:
            print(f"    [Batch {batch_num}] ✗ {os.path.basename(file_path)}: {e}")
            return file_path, {
                "error": str(e),
            }

    def _analyze_single_file_with_agent(
        self, file_path: str, batch_num: int, file_num: int, repo_path: str
    ) -> Tuple[str, dict]:
        """Analyze a single file with a fresh agent to avoid context accumulation.

        Args:
            file_path (str): File path to analyze
            batch_num (int): Batch number for logging
            file_num (int): File number within the batch
            repo_path (str): Repository path

        Returns:
            Tuple[str, dict]: (file_path, file_analysis_result)
        """
        # Create a fresh agent for each file
        file_agent = self._create_batch_agent()

        # Create a single-file prompt
        prompt = f"""
                    Analyze this code file:

                    File path: {file_path}

                    Use code_file_analysis_tool to analyze the file, then provide the analysis in this exact JSON format:
                    {{
                        "language": "...",
                        "functions": [...],
                        "classes": [...],
                        "complexity_score": 5,
                        "lines_of_code": 100,
                        "summary": "..."
                    }}

                    Important:
                    - Call code_file_analysis_tool with the file path AS IS
                    - Return ONLY the JSON structure above
                    - Do NOT add extra text outside the JSON
                """

        initial_state = AgentState(
            messages=[HumanMessage(content=prompt)],
            repo_path=repo_path,
            wiki_path="",
        )

        # Run the agent workflow with fresh context
        final_state = None
        try:
            for state in file_agent.stream(
                initial_state,
                stream_mode="values",
                config={
                    "configurable": {
                        "thread_id": f"batch-{batch_num}-file-{file_num}-{datetime.now().timestamp()}"
                    },
                    "recursion_limit": 50,
                },
            ):
                final_state = state

            # Extract result
            if final_state:
                last_message = final_state["messages"][-1]
                if hasattr(last_message, "content"):
                    try:
                        content = last_message.content
                        import re

                        json_match = re.search(r"\{[\s\S]*\}", content)
                        if json_match:
                            parsed_result = json.loads(json_match.group())
                            return file_path, parsed_result
                    except json.JSONDecodeError as e:
                        return file_path, {
                            "error": "JSON parse error",
                            "raw_output": last_message.content[:300],
                        }

            return file_path, {"error": "No result from agent"}

        except Exception as e:
            return file_path, {"error": str(e)}

    def _analyze_batch_with_agent(
        self, batch: List[str], batch_num: int, repo_path: str
    ) -> Tuple[int, dict]:
        """Analyze a batch of files using dedicated LLM agent instances (one per file).

        Args:
            batch (List[str]): List of file paths to analyze
            batch_num (int): Batch number for logging
            repo_path (str): Repository path

        Returns:
            Tuple[int, dict]: (batch_num, batch_results)
        """
        print(f"  [Batch {batch_num}] Starting analysis of {len(batch)} files...")

        batch_results = {}

        # Analyze each file with a fresh agent to avoid context accumulation
        for i, file_path in enumerate(batch, 1):
            print(
                f"    [Batch {batch_num}] Analyzing file {i}/{len(batch)}: {os.path.basename(file_path)}"
            )
            file_path_result, file_result = self._analyze_single_file_with_agent(
                file_path, batch_num, i, repo_path
            )
            batch_results[file_path_result] = file_result

        print(
            f"  [Batch {batch_num}] ✓ Completed ({len(batch_results)} files analyzed)"
        )
        return batch_num, batch_results

    def run(
        self,
        repo_path: str,
        file_list: list,
        batch_size: int = 1,
        parallel_batches: bool = True,
        max_workers: int = 100,
    ) -> dict:
        """Analyze core code files with parallel batch processing.

        Args:
            repo_path (str): Local path to the repository
            file_list (list): List of file paths to analyze
            batch_size (int): Number of files to analyze in one batch (default 1)
            parallel_batches (bool): Whether to process batches in parallel (default True)
            max_workers (int): Maximum number of parallel batch workers (default 100)

        Returns:
            dict: Analysis results for all files
        """
        if not file_list:
            return {
                "total_files": 0,
                "analyzed_files": 0,
                "files": {},
                "summary": {
                    "total_functions": 0,
                    "total_classes": 0,
                    "average_complexity": 0,
                    "total_lines": 0,
                },
            }

        # Filter and validate files
        code_extensions = {
            ".py",
            ".js",
            ".java",
            ".cpp",
            ".c",
            ".go",
            ".rs",
            ".ts",
            ".jsx",
            ".tsx",
            ".h",
            ".hpp",
        }
        valid_files = []
        for f in file_list:
            if not os.path.isabs(f):
                full_path = os.path.join(repo_path, f)
            else:
                full_path = f

            if os.path.exists(full_path):
                if any(full_path.endswith(ext) for ext in code_extensions):
                    valid_files.append(full_path)
            else:
                print(f"Warning: File {full_path} does not exist, skipping...")

        if not valid_files:
            return {
                "total_files": len(file_list),
                "analyzed_files": 0,
                "files": {},
                "summary": {
                    "total_functions": 0,
                    "total_classes": 0,
                    "average_complexity": 0,
                    "total_lines": 0,
                },
                "warning": "No valid code files found to analyze",
            }

        # Limit files
        max_files = 1000
        if len(valid_files) > max_files:
            valid_files = valid_files[:max_files]
            print(f"Warning: Analyzing only first {max_files} files to avoid overflow")

        # Sort files by size (largest first) for better load balancing
        print("\nSorting files by size...")
        file_sizes = []
        for f in valid_files:
            try:
                size = os.path.getsize(f)
                file_sizes.append((f, size))
            except OSError:
                file_sizes.append((f, 0))

        # Sort by size in descending order
        file_sizes.sort(key=lambda x: x[1], reverse=True)
        sorted_files = [f for f, _ in file_sizes]

        total_size = sum(size for _, size in file_sizes)
        print(f"Total size: {total_size / 1024:.2f} KB")
        print(f"Average file size: {total_size / len(file_sizes) / 1024:.2f} KB")
        print(f"Largest file: {file_sizes[0][1] / 1024:.2f} KB")
        print(f"Smallest file: {file_sizes[-1][1] / 1024:.2f} KB")

        # Split into batches using greedy algorithm for balanced batch sizes
        num_batches = (len(sorted_files) + batch_size - 1) // batch_size
        batches = [[] for _ in range(num_batches)]
        batch_sizes = [0] * num_batches

        # Greedy assignment: assign each file to the batch with smallest current size
        for file_path, file_size in file_sizes:
            # Find batch with minimum total size
            min_batch_idx = batch_sizes.index(min(batch_sizes))
            batches[min_batch_idx].append(file_path)
            batch_sizes[min_batch_idx] += file_size

        # Remove empty batches
        batches = [b for b in batches if b]

        print(f"\nCreated {len(batches)} balanced batches:")
        for i, (batch, size) in enumerate(zip(batches, batch_sizes[: len(batches)]), 1):
            print(f"  Batch {i}: {len(batch)} files, {size / 1024:.2f} KB")

        all_results = {}

        if parallel_batches and len(batches) > 1:
            # ========== 批次间并行处理 ==========
            print(
                f"\n Processing {len(batches)} batches in PARALLEL (max {max_workers} concurrent batches)..."
            )

            # start_time = datetime.now()

            with ThreadPoolExecutor(
                max_workers=min(len(batches), max_workers)
            ) as executor:
                # 为每个批次提交一个独立的 agent 任务
                future_to_batch = {
                    executor.submit(
                        self._analyze_batch_with_agent, batch, i + 1, repo_path
                    ): i
                    for i, batch in enumerate(batches)
                }

                # 收集结果（按完成顺序）
                for future in as_completed(future_to_batch):
                    batch_idx = future_to_batch[future]
                    try:
                        batch_num, batch_results = future.result()
                        all_results.update(batch_results)
                        print(f"✓ Batch {batch_num} results merged into final results")
                    except Exception as e:
                        print(f"✗ Batch {batch_idx + 1} failed with exception: {e}")
                        # Add error results for failed batch
                        for file_path in batches[batch_idx]:
                            all_results[file_path] = {
                                "error": f"Batch execution failed: {e}"
                            }
        else:
            # ========== 批次间串行处理 ==========
            print(f"\n Processing {len(batches)} batches SEQUENTIALLY...")
            for i, batch in enumerate(batches):
                batch_num, batch_results = self._analyze_batch_with_agent(
                    batch, i + 1, repo_path
                )
                all_results.update(batch_results)

        # Calculate summary statistics
        total_functions = 0
        total_classes = 0
        total_complexity = 0
        total_lines = 0
        analyzed_count = 0

        for file_path, analysis in all_results.items():
            if "error" not in analysis:
                analyzed_count += 1
                total_functions += len(analysis.get("functions", []))
                total_classes += len(analysis.get("classes", []))
                total_complexity += analysis.get("complexity_score", 0)
                total_lines += analysis.get("lines_of_code", 0)

        avg_complexity = total_complexity / analyzed_count if analyzed_count > 0 else 0

        # end_time = datetime.now()

        # print(f"\n Total analysis time: {end_time - start_time}\n")

        return {
            "total_files": len(file_list),
            "analyzed_files": analyzed_count,
            "files": all_results,
            "summary": {
                "total_functions": total_functions,
                "total_classes": total_classes,
                "average_complexity": round(avg_complexity, 2),
                "total_lines": total_lines,
                "languages": list(
                    set(
                        analysis.get("language", "unknown")
                        for analysis in all_results.values()
                        if "error" not in analysis
                    )
                ),
            },
            "parallel_mode": (
                "batches_parallel"
                if parallel_batches and len(batches) > 1
                else "sequential"
            ),
        }


# ========== CodeAnalysisAgentTest ==========
def CodeAnalysisAgentTest():
    llm = CONFIG.get_llm()
    tools = [code_file_analysis_tool, read_file_tool]
    code_agent = CodeAnalysisAgent(llm, tools)

    repo_path = "/mnt/zhongjf25/workspace/code-atlas/.repos/facebook_zstd"

    # 收集文件
    file_list = []
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in [".git", "node_modules", "__pycache__"]]
        for file in files:
            if file.endswith((".c", ".h")) and len(file_list) < 1000:
                file_list.append(os.path.join(root, file))

    print(f"Found {len(file_list)} files for analysis")

    code_analysis = code_agent.run(
        repo_path=repo_path,
        file_list=file_list,
        batch_size=1,
        parallel_batches=True,
        max_workers=100,  # 最大并行批次数
    )

    print("\n" + "=" * 60)
    print(f"Analysis Mode: {code_analysis.get('parallel_mode', 'unknown')}")
    print(f"Total Files: {code_analysis['total_files']}")
    print(f"Analyzed Files: {code_analysis['analyzed_files']}")
    print(f"Total Functions: {code_analysis['summary']['total_functions']}")
    print(f"Total Classes: {code_analysis['summary']['total_classes']}")
    print(f"Average Complexity: {code_analysis['summary']['average_complexity']}")
    print("=" * 60)


# CodeAnalysisAgentTest()
# ========== CodeAnalysisAgentTest ==========


# ========== 3. DocGenerationAgent ==========
class DocGenerationAgent:
    def __init__(self, llm, tools):
        self.llm = llm.bind_tools(tools, parallel_tool_calls=False)
        self.tools = tools
        self.tool_executor = ToolNode(tools)
        self.memory = InMemorySaver()
        self.app = self._build_app()

    def _build_app(self):
        """Build the agent workflow graph."""
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("tools", self._tool_executor_node)
        workflow.set_entry_point("agent")
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",
                "end": END,
            },
        )
        workflow.add_edge("tools", "agent")
        return workflow.compile(checkpointer=self.memory)

    def _should_continue(self, state: AgentState) -> str:
        """Determine whether to continue or end."""
        messages = state["messages"]
        last_message = messages[-1]
        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return "end"
        else:
            return "continue"

    def _tool_executor_node(self, state: AgentState) -> AgentState:
        """Execute tools and return results."""
        return self.tool_executor.invoke(state)

    def _agent_node(self, state: AgentState) -> AgentState:
        """Call LLM with current state."""
        system_prompt = SystemMessage(
            content="""You are a technical documentation writer. Your task is to generate comprehensive Wiki documentation.

                        IMPORTANT RULES:
                        1. Generate well-structured Markdown documents
                        2. Use appropriate headers, lists, code blocks, and formatting
                        3. Include examples and explanations where necessary
                        4. Use write_file_tool to save each document
                        5. After writing all files, return a summary in JSON format

                        Generate the following documents:
                        1. **README.md**: Overview of the repository
                        - Project name and description
                        - Main features
                        - Technology stack
                        - Quick start guide
                        
                        2. **ARCHITECTURE.md**: System architecture
                        - Directory structure explanation
                        - Main components and their responsibilities
                        - Data flow and interactions
                        
                        3. **API.md**: API documentation (if applicable)
                        - Main functions/classes
                        - Parameters and return values
                        - Usage examples
                        
                        4. **DEVELOPMENT.md**: Development guide
                        - Setup instructions
                        - Build and test commands
                        - Contribution guidelines

                        Return final summary in this JSON format:
                        {
                            "generated_files": ["list", "of", "file", "paths"],
                            "total_files": 4,
                            "status": "success"
                        }

                        Do NOT include text outside the JSON structure in your final response.
                    """
        )
        response = self.llm.invoke([system_prompt] + state["messages"])
        return {"messages": [response]}

    def run(self, repo_info: dict, code_analysis: dict, wiki_path: str) -> dict:
        """Generate Markdown documentation.

        Args:
            repo_info (dict): Repository information from RepoInfoAgent
            code_analysis (dict): Code analysis results from CodeAnalysisAgent
            wiki_path (str): Path to save wiki files

        Returns:
            dict: Summary of generated documents
        """
        # Ensure wiki directory exists
        if not os.path.exists(wiki_path):
            os.makedirs(wiki_path)
            print(f"Created wiki directory: {wiki_path}")

        # Prepare structured information for the agent
        repo_summary = {
            "name": repo_info.get("repo_name", "Unknown"),
            "description": repo_info.get("description", "No description"),
            "language": repo_info.get("main_language", "Unknown"),
            "structure": repo_info.get("structure", []),
            "total_commits": len(repo_info.get("commits", [])),
        }

        code_summary = {
            "total_files_analyzed": code_analysis.get("analyzed_files", 0),
            "total_functions": code_analysis["summary"].get("total_functions", 0),
            "total_classes": code_analysis["summary"].get("total_classes", 0),
            "average_complexity": code_analysis["summary"].get("average_complexity", 0),
            "languages": code_analysis["summary"].get("languages", []),
        }

        # Get top 5 most important files for detailed documentation
        analyzed_files = code_analysis.get("files", {})
        important_files = []
        for file_path, analysis in list(analyzed_files.items())[:5]:
            if "error" not in analysis:
                important_files.append(
                    {
                        "path": file_path,
                        "functions": [
                            f["name"] for f in analysis.get("functions", [])[:3]
                        ],
                        "classes": [c["name"] for c in analysis.get("classes", [])[:3]],
                        "summary": analysis.get("summary", "No summary"),
                    }
                )

        prompt = f"""
                    Generate comprehensive Wiki documentation for the repository.

                    **Repository Information:**
                    {json.dumps(repo_summary, indent=2)}

                    **Code Analysis Summary:**
                    {json.dumps(code_summary, indent=2)}

                    **Important Files (for API documentation):**
                    {json.dumps(important_files, indent=2)}

                    **Target Wiki Directory:** {wiki_path}

                    **Tasks:**
                    1. Generate README.md with project overview, features, and quick start
                    2. Generate ARCHITECTURE.md with directory structure and component explanations
                    3. Generate API.md with documentation for the important files listed above
                    4. Generate DEVELOPMENT.md with setup and development instructions

                    Use write_file_tool to save each document to the wiki directory.
                    After completing all documents, provide a summary in the JSON format specified.

                    **Important Guidelines:**
                    - Use clear headings and subheadings
                    - Include code examples in appropriate language-specific code blocks
                    - Add tables for structured information where applicable
                    - Keep language professional and concise
                    - Ensure all file paths are correct (use absolute paths)
                """

        initial_state = AgentState(
            messages=[HumanMessage(content=prompt)],
            repo_path="",
            wiki_path=wiki_path,
        )

        # Run the agent workflow
        print("=== Generating Wiki Documentation ===")
        final_state = None
        generated_files = []

        for state in self.app.stream(
            initial_state,
            stream_mode="values",
            config={
                "configurable": {"thread_id": f"doc-gen-{datetime.now().timestamp()}"},
                "recursion_limit": 50,
            },
        ):
            final_state = state
            last_msg = state["messages"][-1]

            # Track file generation
            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                for tool_call in last_msg.tool_calls:
                    if tool_call["name"] == "write_file_tool":
                        file_path = tool_call["args"].get("file_path", "")
                        if file_path and file_path not in generated_files:
                            generated_files.append(file_path)
                            print(f"  ✓ Generated: {os.path.basename(file_path)}")

        # Extract final result
        result = {
            "generated_files": generated_files,
            "total_files": len(generated_files),
            "status": "success" if generated_files else "partial",
            "wiki_path": wiki_path,
        }

        if final_state:
            last_message = final_state["messages"][-1]
            if hasattr(last_message, "content"):
                try:
                    content = last_message.content
                    import re

                    json_match = re.search(r"\{[\s\S]*\}", content)
                    if json_match:
                        parsed_result = json.loads(json_match.group())
                        # Merge with tracked results
                        result.update(parsed_result)
                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse final JSON: {e}")
                    result["warning"] = "Could not parse final summary"

        # Verify generated files
        verified_files = [f for f in generated_files if os.path.exists(f)]
        result["verified_files"] = verified_files
        result["verification_status"] = (
            "complete" if len(verified_files) == len(generated_files) else "incomplete"
        )

        print(f"\n=== Documentation Generation Complete ===")
        print(f"Total files: {result['total_files']}")
        print(f"Verified files: {len(verified_files)}")

        return result


# ========== DocGenerationAgentTest ==========
def DocGenerationAgentTest():
    llm = CONFIG.get_llm()
    tools = [write_file_tool, read_file_tool]
    doc_agent = DocGenerationAgent(llm, tools)

    # Mock data for testing
    repo_info = {
        "repo_name": "facebook_zstd",
        "description": "Zstandard - Fast real-time compression algorithm",
        "main_language": "C",
        "structure": [
            ".github",
            "contrib",
            "doc",
            "examples",
            "lib",
            "programs",
            "tests",
        ],
        "commits": [{"sha": "abc123", "message": "Update API"}],
    }

    code_analysis = {
        "total_files": 4,
        "analyzed_files": 4,
        "files": {
            "/path/to/file1.c": {
                "language": "C",
                "functions": [
                    {
                        "name": "compress_data",
                        "signature": "int compress_data(void* src, size_t size)",
                    }
                ],
                "classes": [],
                "complexity_score": 6,
                "lines_of_code": 350,
                "summary": "Main compression function implementation",
            },
        },
        "summary": {
            "total_functions": 25,
            "total_classes": 0,
            "average_complexity": 5.5,
            "total_lines": 1500,
            "languages": ["C"],
        },
    }

    wiki_path = "/mnt/zhongjf25/workspace/code-atlas/.wikis/test_output"

    result = doc_agent.run(repo_info, code_analysis, wiki_path)
    print(json.dumps(result, indent=2))


# DocGenerationAgentTest()
# ========== DocGenerationAgentTest ==========


# ========== 4. SummaryAgent ==========
class SummaryAgent:
    def __init__(self, llm, tools):
        self.llm = llm.bind_tools(tools, parallel_tool_calls=False)
        self.tools = tools
        self.tool_executor = ToolNode(tools)
        self.memory = InMemorySaver()
        self.app = self._build_app()

    def _build_app(self):
        """Build the agent workflow graph."""
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("tools", self.tool_executor)
        workflow.set_entry_point("agent")
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",
                "end": END,
            },
        )
        workflow.add_edge("tools", "agent")
        return workflow.compile(checkpointer=self.memory)

    def _should_continue(self, state: AgentState) -> str:
        """Determine whether to continue or end."""
        messages = state["messages"]
        last_message = messages[-1]
        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return "end"
        else:
            return "continue"

    def _agent_node(self, state: AgentState) -> AgentState:
        """Call LLM with current state."""
        system_prompt = SystemMessage(
            content="""You are a documentation organizer. Your task is to create a comprehensive index and summary for Wiki documentation.

                        IMPORTANT RULES:
                        1. Generate a well-structured INDEX.md file
                        2. Include links to all generated documents
                        3. Provide brief descriptions for each document
                        4. Create a logical navigation structure
                        5. Use write_file_tool to save the index file
                        6. Return a summary in JSON format

                        The INDEX.md should include:
                        1. **Table of Contents**: Links to all wiki documents
                        2. **Document Descriptions**: Brief overview of each document's purpose
                        3. **Quick Links**: Navigation to important sections
                        4. **Repository Statistics**: Summary of analyzed data

                        Return final result in this JSON format:
                        {
                            "index_file": "path/to/INDEX.md",
                            "total_documents": 5,
                            "status": "success"
                        }

                        Do NOT include text outside the JSON structure in your final response.
                    """
        )
        response = self.llm.invoke([system_prompt] + state["messages"])
        return {"messages": [response]}

    def run(
        self,
        docs: list,
        wiki_path: str,
        repo_info: dict = None,
        code_analysis: dict = None,
    ) -> dict:
        """Generate index and table of contents.

        Args:
            docs (list): List of generated documents with metadata
            wiki_path (str): Path to the wiki directory
            repo_info (dict, optional): Repository information for statistics
            code_analysis (dict, optional): Code analysis summary for statistics

        Returns:
            dict: Summary of index generation
        """
        # Prepare document information
        doc_descriptions = {
            "README.md": "Project overview, features, and quick start guide",
            "ARCHITECTURE.md": "System architecture and component explanations",
            "API.md": "API documentation with usage examples",
            "DEVELOPMENT.md": "Setup instructions and development guidelines",
        }

        doc_list = []
        for doc_path in docs:
            filename = os.path.basename(doc_path)
            doc_list.append(
                {
                    "filename": filename,
                    "path": doc_path,
                    "description": doc_descriptions.get(filename, "Documentation file"),
                }
            )

        # Prepare statistics
        statistics = {}
        if repo_info:
            statistics["repository"] = {
                "name": repo_info.get("repo_name", "Unknown"),
                "language": repo_info.get("main_language", "Unknown"),
                "directories": len(repo_info.get("structure", [])),
                "commits": len(repo_info.get("commits", [])),
            }

        if code_analysis:
            statistics["code_analysis"] = {
                "files_analyzed": code_analysis.get("analyzed_files", 0),
                "total_functions": code_analysis.get("summary", {}).get(
                    "total_functions", 0
                ),
                "total_classes": code_analysis.get("summary", {}).get(
                    "total_classes", 0
                ),
                "average_complexity": code_analysis.get("summary", {}).get(
                    "average_complexity", 0
                ),
            }

        prompt = f"""
                    Generate a comprehensive INDEX.md file for the Wiki documentation.

                    **Generated Documents:**
                    {json.dumps(doc_list, indent=2)}

                    **Repository Statistics:**
                    {json.dumps(statistics, indent=2)}

                    **Target Wiki Directory:** {wiki_path}

                    **Tasks:**
                    1. Create INDEX.md with:
                    - Project title and description
                    - Table of contents with links to all documents
                    - Brief description for each document
                    - Repository statistics section
                    - Quick navigation links

                    2. Use Markdown formatting:
                    - Use headers (##, ###) for sections
                    - Use bullet points for lists
                    - Use links: [Document Name](./filename.md)
                    - Use tables for statistics

                    3. Save the file using write_file_tool to {wiki_path}/INDEX.md

                    **Example Structure:**
                    ```markdown
                    # Project Documentation Index

                    ## Table of Contents
                    - [README](./README.md) - Project overview
                    - [Architecture](./ARCHITECTURE.md) - System design
                    ...

                    ## Repository Statistics
                    | Metric | Value |
                    |--------|-------|
                    | Language | C |
                    | Functions | 25 |
                    ...

                    ## Quick Links
                    - [Getting Started](./README.md#quick-start)
                    - [API Reference](./API.md)
                    ```

                    After saving the file, return the summary in JSON format.
                """

        initial_state = AgentState(
            messages=[HumanMessage(content=prompt)],
            repo_path="",
            wiki_path=wiki_path,
        )

        # Run the agent workflow
        print("=== Generating Wiki Index ===")
        final_state = None
        index_file = None

        for state in self.app.stream(
            initial_state,
            stream_mode="values",
            config={
                "configurable": {"thread_id": f"summary-{datetime.now().timestamp()}"},
                "recursion_limit": 30,
            },
        ):
            final_state = state
            last_msg = state["messages"][-1]

            # Track index file creation
            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                for tool_call in last_msg.tool_calls:
                    if tool_call["name"] == "write_file_tool":
                        file_path = tool_call["args"].get("file_path", "")
                        if "INDEX.md" in file_path:
                            index_file = file_path
                            print(f"  ✓ Generated: INDEX.md")

        # Extract final result
        result = {
            "index_file": index_file or f"{wiki_path}/INDEX.md",
            "total_documents": len(docs) + 1,  # +1 for INDEX.md
            "status": "success" if index_file else "partial",
            "wiki_path": wiki_path,
        }

        if final_state:
            last_message = final_state["messages"][-1]
            if hasattr(last_message, "content"):
                try:
                    content = last_message.content
                    import re

                    json_match = re.search(r"\{[\s\S]*\}", content)
                    if json_match:
                        parsed_result = json.loads(json_match.group())
                        result.update(parsed_result)
                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse final JSON: {e}")
                    result["warning"] = "Could not parse final summary"

        # Verify index file exists
        if index_file and os.path.exists(index_file):
            result["verification_status"] = "success"
            print(f"\n=== Index Generation Complete ===")
            print(f"Index file: {index_file}")
        else:
            result["verification_status"] = "failed"
            print(f"\nWarning: Index file may not have been created")

        return result


# ========== SummaryAgentTest ==========
def SummaryAgentTest():
    llm = CONFIG.get_llm()
    tools = [write_file_tool, read_file_tool]
    summary_agent = SummaryAgent(llm, tools)

    # Mock data for testing
    docs = [
        "/mnt/zhongjf25/workspace/code-atlas/.wikis/test_output/README.md",
        "/mnt/zhongjf25/workspace/code-atlas/.wikis/test_output/ARCHITECTURE.md",
        "/mnt/zhongjf25/workspace/code-atlas/.wikis/test_output/API.md",
        "/mnt/zhongjf25/workspace/code-atlas/.wikis/test_output/DEVELOPMENT.md",
    ]

    repo_info = {
        "repo_name": "facebook_zstd",
        "description": "Zstandard - Fast real-time compression algorithm",
        "main_language": "C",
        "structure": [
            ".github",
            "contrib",
            "doc",
            "examples",
            "lib",
            "programs",
            "tests",
        ],
        "commits": [{"sha": "abc123", "message": "Update API"}],
    }

    code_analysis = {
        "analyzed_files": 4,
        "summary": {
            "total_functions": 25,
            "total_classes": 0,
            "average_complexity": 5.5,
            "total_lines": 1500,
        },
    }

    wiki_path = "/mnt/zhongjf25/workspace/code-atlas/.wikis/test_output"

    result = summary_agent.run(docs, wiki_path, repo_info, code_analysis)
    print(json.dumps(result, indent=2))


# SummaryAgentTest()
# ========== SummaryAgentTest ==========


# ========== 5. WikiSupervisor ==========
class WikiSupervisor:
    def __init__(
        self, repo_path: str, wiki_path: str, owner: str = None, repo_name: str = None
    ):
        """Initialize the Wiki Supervisor.

        Args:
            repo_path (str): Local path to the repository
            wiki_path (str): Path to save wiki files
            owner (str, optional): Repository owner for remote info
            repo_name (str, optional): Repository name for remote info
        """
        self.repo_path = repo_path
        self.wiki_path = wiki_path
        self.owner = owner
        self.repo_name = repo_name
        self.llm = CONFIG.get_llm()

        # Initialize agents for each stage
        self.repo_agent = RepoInfoAgent(
            self.llm,
            [
                get_repo_structure_tool,
                get_repo_basic_info_tool,
                get_repo_commit_info_tool,
            ],
        )
        self.code_agent = CodeAnalysisAgent(
            self.llm, [code_file_analysis_tool, read_file_tool]
        )
        self.doc_agent = DocGenerationAgent(self.llm, [write_file_tool, read_file_tool])
        self.summary_agent = SummaryAgent(self.llm, [write_file_tool, read_file_tool])

        # Store results from each stage
        self.repo_info = None
        self.code_analysis = None
        self.doc_result = None
        self.summary_result = None

    def generate(self, max_files: int = 50) -> Dict[str, Any]:
        """Execute the complete wiki generation pipeline.

        Args:
            max_files (int): Maximum number of files to analyze (default 10)

        Returns:
            Dict[str, Any]: Summary of the entire pipeline execution
        """
        print("\n" + "=" * 60)
        print("WIKI GENERATION PIPELINE STARTED")
        print("=" * 60)
        all_start_time = datetime.now()

        try:
            # Stage 1: Collect repository information
            print("\n" + "=" * 60)
            print("Stage 1: Collecting Repository Information")
            print("=" * 60)
            start_time = datetime.now()
            self.repo_info = self.repo_agent.run(
                repo_path=self.repo_path, owner=self.owner, repo_name=self.repo_name
            )
            print(f"✓ Repository: {self.repo_info.get('repo_name', 'Unknown')}")
            print(f"✓ Language: {self.repo_info.get('main_language', 'Unknown')}")
            print(f"✓ Directories: {len(self.repo_info.get('structure', []))}")
            print(f"✓ Commits: {len(self.repo_info.get('commits', []))}")
            print(f"✓ Stage 1 Time taken: {datetime.now() - start_time}")

            # Stage 2: Analyze code files
            print("\n" + "=" * 60)
            print("Stage 2: Analyzing Code Files")
            print("=" * 60)
            start_time = datetime.now()

            # Intelligently select files to analyze
            file_list = self._select_important_files(self.repo_info, max_files)

            if not file_list:
                print("⚠ No code files found to analyze")
                self.code_analysis = {
                    "total_files": 0,
                    "analyzed_files": 0,
                    "files": {},
                    "summary": {
                        "total_functions": 0,
                        "total_classes": 0,
                        "average_complexity": 0,
                        "total_lines": 0,
                        "languages": [],
                    },
                }
            else:
                print(f"Selected {len(file_list)} files for analysis:")
                for f in file_list[:5]:  # Show first 5
                    print(f"  - {os.path.basename(f)}")
                if len(file_list) > 5:
                    print(f"  ... and {len(file_list) - 5} more")

                self.code_analysis = self.code_agent.run(
                    repo_path=self.repo_path,
                    file_list=file_list,
                    batch_size=min(5, len(file_list)),
                    parallel_batches=True,
                    max_workers=10,
                )
                print(f"✓ Analyzed {self.code_analysis.get('analyzed_files', 0)} files")
                print(
                    f"✓ Total functions: {self.code_analysis['summary'].get('total_functions', 0)}"
                )
                print(
                    f"✓ Total classes: {self.code_analysis['summary'].get('total_classes', 0)}"
                )
                print(
                    f"✓ Average complexity: {self.code_analysis['summary'].get('average_complexity', 0)}"
                )
                print(f"✓ Stage 2 Time taken: {datetime.now() - start_time}")

            # Stage 3: Generate documentation
            print("\n" + "=" * 60)
            print("Stage 3: Generating Documentation")
            print("=" * 60)
            start_time = datetime.now()

            self.doc_result = self.doc_agent.run(
                repo_info=self.repo_info,
                code_analysis=self.code_analysis,
                wiki_path=self.wiki_path,
            )
            generated_docs = self.doc_result.get("generated_files", [])
            print(f"✓ Generated {len(generated_docs)} documents")
            print(f"✓ Stage 3 Time taken: {datetime.now() - start_time}")

            # Stage 4: Generate index
            print("\n" + "=" * 60)
            print("Stage 4: Generating Index")
            print("=" * 60)
            start_time = datetime.now()

            self.summary_result = self.summary_agent.run(
                docs=generated_docs,
                wiki_path=self.wiki_path,
                repo_info=self.repo_info,
                code_analysis=self.code_analysis,
            )
            print(f"✓ Index file: {self.summary_result.get('index_file', 'N/A')}")
            print(f"✓ Stage 4 Time taken: {datetime.now() - start_time}")

            # Final summary
            print("\n" + "=" * 60)
            print("WIKI GENERATION PIPELINE COMPLETED")
            print(f"Total Time taken: {datetime.now() - all_start_time}")
            print("=" * 60)

            pipeline_summary = self._generate_pipeline_summary()
            self._print_summary(pipeline_summary)

            return pipeline_summary

        except Exception as e:
            print(f"\n Error during wiki generation: {e}")
            import traceback

            traceback.print_exc()
            return {
                "status": "failed",
                "error": str(e),
                "stage": self._get_current_stage(),
            }

    def _select_important_files(self, repo_info: dict, max_files: int) -> list:
        """Intelligently select important files for analysis.

        Args:
            repo_info (dict): Repository information
            max_files (int): Maximum number of files to select

        Returns:
            list: List of file paths to analyze
        """
        code_extensions = {
            ".py",
            ".js",
            ".java",
            ".cpp",
            ".c",
            ".go",
            ".rs",
            ".ts",
            ".jsx",
            ".tsx",
            ".h",
            ".hpp",
            ".cs",
            ".rb",
            ".php",
        }

        file_list = []
        structure = repo_info.get("structure", [])

        # Priority directories (analyze these first)
        priority_dirs = ["src", "lib", "core", "app", "main", "api", "pkg", "internal"]

        print(f"\nSearching for code files (max: {max_files})...")
        print(f"Repository structure: {structure}")

        # Phase 1: Search in priority directories
        print("\nPhase 1: Searching priority directories...")
        for priority_dir in priority_dirs:
            if len(file_list) >= max_files:
                break

            for root_dir in structure:
                if len(file_list) >= max_files:
                    break

                # Match priority directory in structure
                # Use case-insensitive matching and check if priority_dir is in the path
                if priority_dir.lower() in root_dir.lower():
                    dir_path = os.path.join(self.repo_path, root_dir)
                    if os.path.isdir(dir_path):
                        print(f"  Scanning priority directory: {root_dir}")
                        collected = self._collect_code_files_from_dir(
                            dir_path, code_extensions, max_files - len(file_list)
                        )
                        file_list.extend(collected)
                        print(
                            f"    Found {len(collected)} files, total: {len(file_list)}"
                        )

        # Phase 2: Search remaining directories if needed
        if len(file_list) < max_files:
            print(
                f"\nPhase 2: Searching remaining directories (need {max_files - len(file_list)} more files)..."
            )
            for root_dir in structure:
                if len(file_list) >= max_files:
                    break

                # Skip if already searched
                if any(
                    priority_dir.lower() in root_dir.lower()
                    for priority_dir in priority_dirs
                ):
                    continue

                dir_path = os.path.join(self.repo_path, root_dir)
                if os.path.isdir(dir_path):
                    print(f"  Scanning directory: {root_dir}")
                    collected = self._collect_code_files_from_dir(
                        dir_path, code_extensions, max_files - len(file_list)
                    )
                    if collected:
                        file_list.extend(collected)
                        print(
                            f"    Found {len(collected)} files, total: {len(file_list)}"
                        )

        # Phase 3: If still insufficient, do a full repository scan
        if len(file_list) < max_files:
            print(
                f"\nPhase 3: Full repository scan (need {max_files - len(file_list)} more files)..."
            )
            remaining = self._collect_code_files_from_dir(
                self.repo_path,
                code_extensions,
                max_files - len(file_list),
                exclude_existing=file_list,
            )
            file_list.extend(remaining)
            print(f"  Found {len(remaining)} additional files, total: {len(file_list)}")

        print(f"\n✓ Selected {len(file_list)} files for analysis")
        return file_list[:max_files]

    def _collect_code_files_from_dir(
        self,
        dir_path: str,
        extensions: set,
        max_count: int,
        exclude_existing: list = None,
    ) -> list:
        """Collect code files from a directory.

        Args:
            dir_path (str): Directory path to search
            extensions (set): Set of file extensions to include
            max_count (int): Maximum number of files to collect
            exclude_existing (list): List of files to exclude

        Returns:
            list: List of file paths
        """
        if exclude_existing is None:
            exclude_existing = []

        collected = []
        exclude_dirs = {
            ".git",
            "node_modules",
            "__pycache__",
            "build",
            "dist",
            "target",
            "venv",
            "env",
            ".venv",
            ".env",
            "vendor",
            "third_party",
            ".pytest_cache",
            ".mypy_cache",
            ".tox",
            "htmlcov",
        }

        try:
            for root, dirs, files in os.walk(dir_path):
                # Filter out excluded directories
                dirs[:] = [d for d in dirs if d not in exclude_dirs]

                for file in files:
                    if len(collected) >= max_count:
                        return collected

                    # Check file extension
                    if any(file.endswith(ext) for ext in extensions):
                        file_path = os.path.join(root, file)

                        # Skip if already in exclude list
                        if (
                            file_path not in exclude_existing
                            and file_path not in collected
                        ):
                            collected.append(file_path)

        except Exception as e:
            print(f"  Warning: Error scanning {dir_path}: {e}")

        return collected

    def _get_current_stage(self) -> str:
        """Get the current stage of pipeline execution."""
        if self.summary_result:
            return "completed"
        elif self.doc_result:
            return "stage_4_summary"
        elif self.code_analysis:
            return "stage_3_documentation"
        elif self.repo_info:
            return "stage_2_code_analysis"
        else:
            return "stage_1_repo_info"

    def _generate_pipeline_summary(self) -> Dict[str, Any]:
        """Generate a comprehensive summary of the pipeline execution."""
        return {
            "status": "success",
            "wiki_path": self.wiki_path,
            "stages": {
                "repo_info": {
                    "completed": self.repo_info is not None,
                    "repo_name": (
                        self.repo_info.get("repo_name", "N/A")
                        if self.repo_info
                        else "N/A"
                    ),
                    "language": (
                        self.repo_info.get("main_language", "N/A")
                        if self.repo_info
                        else "N/A"
                    ),
                },
                "code_analysis": {
                    "completed": self.code_analysis is not None,
                    "files_analyzed": (
                        self.code_analysis.get("analyzed_files", 0)
                        if self.code_analysis
                        else 0
                    ),
                    "total_functions": (
                        self.code_analysis["summary"].get("total_functions", 0)
                        if self.code_analysis
                        else 0
                    ),
                },
                "documentation": {
                    "completed": self.doc_result is not None,
                    "files_generated": (
                        len(self.doc_result.get("generated_files", []))
                        if self.doc_result
                        else 0
                    ),
                    "verification_status": (
                        self.doc_result.get("verification_status", "N/A")
                        if self.doc_result
                        else "N/A"
                    ),
                },
                "index": {
                    "completed": self.summary_result is not None,
                    "index_file": (
                        self.summary_result.get("index_file", "N/A")
                        if self.summary_result
                        else "N/A"
                    ),
                    "verification_status": (
                        self.summary_result.get("verification_status", "N/A")
                        if self.summary_result
                        else "N/A"
                    ),
                },
            },
            "statistics": {
                "total_documents": (
                    self.summary_result.get("total_documents", 0)
                    if self.summary_result
                    else 0
                ),
                "total_functions": (
                    self.code_analysis["summary"].get("total_functions", 0)
                    if self.code_analysis
                    else 0
                ),
                "total_classes": (
                    self.code_analysis["summary"].get("total_classes", 0)
                    if self.code_analysis
                    else 0
                ),
                "average_complexity": (
                    self.code_analysis["summary"].get("average_complexity", 0)
                    if self.code_analysis
                    else 0
                ),
            },
        }

    def _print_summary(self, summary: Dict[str, Any]):
        """Print a formatted summary of the pipeline execution."""
        print(f"\n Pipeline Summary:")
        print(f"  Wiki Location: {summary['wiki_path']}")
        print(f"\n Statistics:")
        print(f"  Total Documents: {summary['statistics']['total_documents']}")
        print(f"  Functions Analyzed: {summary['statistics']['total_functions']}")
        print(f"  Classes Analyzed: {summary['statistics']['total_classes']}")
        print(f"  Average Complexity: {summary['statistics']['average_complexity']}")

        print(f"\n Stage Completion:")
        for stage_name, stage_info in summary["stages"].items():
            status = "✓" if stage_info.get("completed") else "✗"
            print(f"  {status} {stage_name.replace('_', ' ').title()}")


# ========== WikiSupervisorTest ==========
def WikiSupervisorTest():
    """Test the complete WikiSupervisor pipeline."""
    supervisor = WikiSupervisor(
        repo_path="/mnt/zhongjf25/workspace/code-atlas/.repos/facebook_zstd",
        wiki_path="/mnt/zhongjf25/workspace/code-atlas/.wikis/supervisor_test",
        owner="facebook",
        repo_name="zstd",
    )

    result = supervisor.generate(max_files=20)

    print("\n" + "=" * 60)
    print("Final Result:")
    print(json.dumps(result, indent=2))


WikiSupervisorTest()
