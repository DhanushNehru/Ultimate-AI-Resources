import json
import os
import re

# Sections of the README that are prose, not resource lists
SKIP_SECTION_KEYWORDS = (
    "ultimate-ai-resources",
    "why this list",
    "contents",
    "contribute",
    "tool comparisons",
    "real-world use cases",
    "expert tips",
    "interview",
    "learning challenge",
)

# List items look like: - [Name](link) – Description
PLAIN_ITEM_RE = re.compile(r"^- \[(.*?)\]\((.*?)\)(.*)$", re.MULTILINE)
# Trending / Hidden Gems items look like: - **[Name](link)** – Description
BOLD_ITEM_RE = re.compile(r"^- \*\*\[(.*?)\]\((.*?)\)\*\*(.*)$", re.MULTILINE)
# Description separator: en dash, em dash, hyphen or colon
DESC_SEPARATOR_RE = re.compile(r"^(?:[–—:-])\s*(.*)$")


def clean_title(title):
    """Strip leading emoji / decoration from a heading."""
    return re.sub(r"^[^\w(]+", "", title).strip()


def parse_description(rest):
    rest = rest.strip()
    if not rest:
        return ""
    match = DESC_SEPARATOR_RE.match(rest)
    if match:
        return match.group(1).strip()
    return rest


def infer_difficulty(sub_title):
    name = sub_title.lower()
    if any(x in name for x in ("expert", "advanced", "production", "monitoring", "deployment", "mlops")):
        return "Advanced"
    if any(x in name for x in ("intermediate", "frameworks", "libraries", "deep learning")):
        return "Intermediate"
    return "Beginner"


def parse_items(text, pattern, difficulty):
    items = []
    for name, link, rest in pattern.findall(text):
        items.append({
            "name": name.strip(),
            "link": link.strip(),
            "description": parse_description(rest),
            "difficulty": difficulty,
        })
    return items


def parse_readme(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Split into sections based on ## headers
    sections = re.split(r"\n## ", content)

    data = {
        "categories": [],
        "trending": [],
        "roadmap": "",
        "quick_start": [],
    }

    for section in sections:
        raw_title = section.split("\n")[0].strip()
        title = clean_title(raw_title)
        lowered = raw_title.lower()

        # Skip intro and non-resource prose sections
        if any(x in lowered for x in SKIP_SECTION_KEYWORDS):
            continue

        # Roadmap (Mermaid)
        if "roadmap" in lowered:
            mermaid_match = re.search(r"```mermaid\n(.*?)\n```", section, re.DOTALL)
            if mermaid_match:
                data["roadmap"] = mermaid_match.group(1).strip()
            continue

        # Quick Start guides
        if "quick start" in lowered:
            for opt in re.split(r"#### ", section)[1:]:
                opt_title = opt.split("\n")[0].strip()
                code_match = re.search(r"```python\n(.*?)\n```", opt, re.DOTALL)
                if code_match:
                    data["quick_start"].append({
                        "title": opt_title,
                        "code": code_match.group(1).strip(),
                    })
            continue

        # Trending AI Tools
        if "trending" in lowered:
            for sub in re.split(r"\n### ", section)[1:]:
                sub_title = sub.split("\n")[0].strip()
                for name, link, rest in BOLD_ITEM_RE.findall(sub):
                    data["trending"].append({
                        "name": name.strip(),
                        "link": link.strip(),
                        "description": parse_description(rest),
                        "tag": sub_title,
                    })
            continue

        # Hidden Gems: bold-link list items, shown as a regular category
        if "hidden gems" in lowered:
            items = parse_items(section, BOLD_ITEM_RE, "Beginner")
            if items:
                data["categories"].append({
                    "name": title,
                    "subcategories": [{"name": title, "items": items}],
                })
            continue

        # Standard categories
        category = {"name": title, "subcategories": []}

        for sub in re.split(r"\n### ", section)[1:]:
            sub_title = clean_title(sub.split("\n")[0].strip())
            items = parse_items(sub, PLAIN_ITEM_RE, infer_difficulty(sub_title))
            if items:
                category["subcategories"].append({"name": sub_title, "items": items})

        # Categories without ### sub-headings: items sit directly under the ## heading
        if not category["subcategories"]:
            items = parse_items(section, PLAIN_ITEM_RE, infer_difficulty(title))
            if items:
                category["subcategories"].append({"name": title, "items": items})

        if category["subcategories"]:
            data["categories"].append(category)

    return data


if __name__ == "__main__":
    readme_path = os.path.join(os.path.dirname(__file__), "../README.md")
    output_path = os.path.join(os.path.dirname(__file__), "../src/data/resources.json")

    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    parsed_data = parse_readme(readme_path)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(parsed_data, f, indent=2)
        f.write("\n")

    print(f"Successfully parsed README.md to {output_path}")
