from utils.repo import clone_repo, pull_repo
from agents.rag_agent import RAGAgent
from agents.sub_graph.parent import ParentGraphBuilder
from config import CONFIG
from datetime import datetime


def get_mode() -> str:
    """Get user input for the mode.

    Returns:
        str: The selected mode.
    """
    mode = ""
    while (mode is None) or (mode not in ["generate", "ask"]):
        user_input = input(
            'Choose mode: \nPrint "1" if you want to Generate Wiki Files\nPrint "2" if you want to Ask questions about Wiki Repo\n'
        )
        match user_input:
            case "1":
                mode = "generate"
            case "2":
                mode = "ask"
            case _:
                print("Invalid input. Please enter '1' or '2'.")
    return mode


def get_repo_name() -> str:
    """Get user input for the repository name.

    Returns:
        str: The repository name.
    """
    repo_name = ""
    while repo_name == "":
        user_input = input(
            'Enter the repository name (such as "github:facebook/zstd"): '
        )
        repo_name = user_input.strip()
    return repo_name


def preprocess_repo(repo_name: str) -> tuple[str, str, str, str]:
    """Preprocess the repository name and ensure it is cloned and up to date.

    Args:
        repo_name (str): The repository name in the format "platform:owner/repo".

    Returns:
        tuple[str, str, str, str]: A tuple containing the platform, owner, repo, and repo_path.
    """
    # repo_name = repo_name.replace(" ", "")
    platform, full_repo = repo_name.split(":")
    owner, repo = full_repo.split("/")
    repo_path = f"./.repos/{owner}_{repo}"
    clone_result = clone_repo(platform=platform, owner=owner, repo=repo, dest=repo_path)
    if clone_result:
        print(f"Cloned repository {repo_name} to {repo_path}.")
    else:
        print(f"Repository {repo_name} already exists. Pulling latest changes...")
        pull_result = pull_repo(
            platform=platform, owner=owner, repo=repo, dest=repo_path
        )
        if pull_result:
            print(f"Pulled latest changes for repository {repo_name}.")
        else:
            print(f"Failed to pull latest changes for repository {repo_name}.")

    return platform, owner, repo, repo_path


def display_book():
    # use gitbook to display the generated wiki
    wiki_root = ".wikis"
    display_root = "display"
    import os
    import subprocess
    import shutil

    if not os.path.isdir(wiki_root):
        raise FileNotFoundError(f"Wiki directory not found: {wiki_root}")

    def find_command(name: str) -> str | None:
        return shutil.which(name) or shutil.which(f"{name}.cmd")

    gitbook = find_command("gitbook")
    if not gitbook:
        npm = find_command("npm")
        if not npm:
            raise RuntimeError(
                "Node.js/npm is required to install gitbook-cli. "
                "Install Node.js first, then rerun this command."
            )
        print("GitBook is not installed. Installing...")
        subprocess.run([npm, "install", "-g", "gitbook-cli"], check=True)
        gitbook = find_command("gitbook")
        if not gitbook:
            raise RuntimeError(
                "gitbook-cli installation finished but gitbook was not found on PATH."
            )
    else:
        print("GitBook is already installed.")

    os.makedirs(display_root, exist_ok=True)
    shutil.copytree(
        wiki_root,
        os.path.join(display_root, wiki_root),
        dirs_exist_ok=True,
    )

    subprocess.run([gitbook, "init"], cwd=display_root, check=True)

    summary_path = os.path.join(display_root, "SUMMARY.md")
    with open(summary_path, "w") as f:
        f.write("# Summary\n\n")
        f.write("* [Introduction](README.md)\n")
        for repo in os.listdir(display_root):
            repo_path = os.path.join(display_root, repo)
            if os.path.isdir(repo_path) and repo == wiki_root:
                # Scan for all .md files in the repo directory
                for root, dirs, files in os.walk(repo_path):
                    md_files = [file for file in files if file.endswith(".md")]
                    if md_files:
                        rel_root = os.path.relpath(root, display_root)
                        indent_level = rel_root.count(os.sep) - 1
                        indent = "  " * indent_level
                        if rel_root != repo:
                            folder_name = os.path.basename(root)
                            f.write(f"{indent}* {folder_name}\n")
                        for md in sorted(md_files):
                            md_path = os.path.join(rel_root, md)
                            f.write(f"{indent}  * [{md}]({md_path})\n")
    # gitbook install
    subprocess.run([gitbook, "install"], cwd=display_root, check=True)

    # serve the gitbook
    subprocess.run([gitbook, "serve"], cwd=display_root, check=True)


def main():
    # 1.1 check mode for user input (generate wiki files or ask for repo)
    print("Welcome to CodeAtlas!")
    CONFIG.display()
    mode = get_mode()

    match mode:
        case "generate":
            # 1.2 user input (get repo name or url)
            repo_name = get_repo_name()
            print(f"Mode: {mode}, Repository: {repo_name}")
            # 2.1 check if repo exists locally, if not, clone it
            platform, owner, repo, _repo_path = preprocess_repo(repo_name)

            # use sub-graph agent to build code graph and generate wiki files
            parent_graph_builder = ParentGraphBuilder(branch_mode="all")
            date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            parent_graph_builder.run(
                inputs={
                    "owner": owner,
                    "repo": repo,
                    "platform": platform,
                    "mode": "fast",  # "fast" or "smart"
                    "max_workers": 50,  # 20 worker -> 3 - 4 minutes
                    "date": date,
                    "log": False,
                },
                config={
                    "configurable": {
                        "thread_id": f"wiki-generation-{date}",
                    }
                },
                count_time=True,
            )

            print("Wiki generation completed. Exiting.")
            display_book()
            return
        case "ask":
            print(f"Mode: {mode}")
            rag_agent = RAGAgent()
            rag_agent.run()


if __name__ == "__main__":
    main()
    # display_book()
