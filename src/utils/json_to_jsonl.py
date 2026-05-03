from typing import List, Dict, Any, Tuple, Set
from pathlib import Path
from collections import Counter
from itertools import combinations
import json
import re


id_pattern = r"^[A-Za-z]\d{4,}$"
bracket_pattern = r"\([^()]*\S[^()]*\)"

"""Load KB entities from all JSON files in the specified directory."""
entities: List[Dict] = []
entity_map: Dict[str, Dict[str, Any]] = {}

current_file = Path(__file__).resolve()
main_dir_path = current_file.parent.parent.parent
wikidata_entity_dir = main_dir_path / "data/raw/kb/entity"
kb_dir = main_dir_path / "data/raw/kb"
arch_dir = main_dir_path / "archive"


try:
    # Wikidata
    # Scraping
    # JSON
    # Into
    # JSONL

    # def is_id(s):
    #     """Check if string is 1 letter followed by 4+ digits."""
    #     return bool(re.match(id_pattern, s))

    # # json_files = list(wikidata_entity_dir.glob("*.json"))
    # json_files = [wikidata_entity_dir / "Q6256.json", wikidata_entity_dir / "Q6256_2.json", wikidata_entity_dir / "Q515.json", wikidata_entity_dir / "Q7275.json"]

    # print(f"Found {len(json_files)} JSON files to process")

    # for file_path in json_files:
    #     try:
    #         with open(file_path, "r", encoding="utf-8") as f:
    #             data = json.load(f)

    #         bindings = data.get("bindings", [])

    #         f_type = 0

    #         if bindings[0].get("entity"):
    #             if isinstance(bindings[0].get("entity"), str):
    #                 f_type = 0
    #             else:
    #                 f_type = 1

    #         elif bindings[0].get("city"):
    #             f_type = 2

    #         elif bindings[0].get("country"):
    #             f_type = 3

    #         for binding in bindings:
    #             if f_type == 0:
    #                 kb_id = binding.get("entity", "").split("/")[-1]
    #                 name = binding.get("entityLabel", "")
    #                 alias = binding.get("alias", "")

    #             elif f_type == 1:
    #                 kb_id = binding.get("entity", {}).get("value", "").split("/")[-1]
    #                 name = binding.get("entityLabel", {}).get("value", "")
    #                 alias = binding.get("alias", {}).get("value", "")

    #             elif f_type == 2:
    #                 kb_id = binding.get("city", "").split("/")[-1]
    #                 name = binding.get("cityLabel", "")
    #                 alias = binding.get("alias", "")

    #             elif f_type == 3:
    #                 kb_id = binding.get("country", "").split("/")[-1]
    #                 name = binding.get("countryLabel", "")
    #                 alias = binding.get("alias", "")

    #             if kb_id not in entity_map:
    #                 entity_map[kb_id] = {
    #                     "name": name,
    #                     "aliases": set(),
    #                 }

    #             if alias and alias.lower() != name.lower():
    #                 entity_map[kb_id]["aliases"].add(alias.lower().strip())

    #             entity_map[kb_id]["aliases"].add(name.lower().strip())

    #             if " City" in name or " city" in name:
    #                 cityless = name.lower().strip().replace(" City", "").replace(" city", "")
    #                 entity_map[kb_id]["aliases"].add(cityless)

    #     except json.JSONDecodeError as e:
    #         print(f"Invalid JSON in file {file_path.name}: {e}")
    #         continue
    #     except OSError as e:
    #         print(f"Error reading file {file_path.name}: {e}")
    #         continue

    #     print(f"JSON file {file_path.name} finish parsing")

    # keys = list(entity_map.keys())
    # counter = 0
    # while True:
    #     file = "entity___" + str(counter // 30000) + ".jsonl"
    #     entity_path = wikidata_entity_dir / file

    #     with open(entity_path, 'w') as f:
    #         for i in range(counter, min(counter+30000, len(keys))):
    #             key = keys[i]
    #             value = entity_map[key]

    #             if value["name"] and not is_id(value["name"]) :
    #                 item = {
    #                     "kb_id": key,
    #                     "name": value["name"],
    #                     "aliases": list(value["aliases"]),
    #                 }
    #                 f.write(json.dumps(item) + '\n')
    #         counter += 30000

    #     if counter >= len(keys):
    #         break

    # Concat
    # All
    # JSONL
    # File
    # Into
    # One
    # JSONL
    # File

    # json_files = list(wikidata_entity_dir.glob("*.jsonl"))
    # entity_path = kb_dir / "entity.jsonl"
    # data_list = []

    # print(f"Found {len(json_files)} JSONL files to process")

    # for file_path in json_files:
    #     print(f"Working on file : {file_path}")
    #     try:
    #         with open(file_path, "r", encoding="utf-8") as f:
    #             for line in f:
    #                 if line.strip():  # Skip empty lines
    #                     data_list.append(json.loads(line))

    #     except json.JSONDecodeError as e:
    #         print(f"Invalid JSON in file {file_path.name}: {e}")
    #         continue
    #     except OSError as e:
    #         print(f"Error reading file {file_path.name}: {e}")
    #         continue

    #     with open(entity_path, 'a') as f:
    #         for data in data_list:
    #             f.write(json.dumps(data) + '\n')

    #     data_list = []

    # print("Saved all processed JSON to single JSONL file")

    # Multi
    # JSONL
    # File
    # Into
    # One
    # Consolidate
    # If Key Same

    # jsonl_files: List[Path] = [
    #     kb_dir / "entity.jsonl",
    #     # wikidata_entity_dir / "entity___0.jsonl",
    # ]
    # entity_path: Path = kb_dir / "entity.jsonl"

    # entity_map: Dict[str, Dict[str, str | set]] = {}

    # for file_path in jsonl_files:
    #     print(f"Working on file : {file_path}")

    #     try:
    #         with open(file_path, "r", encoding="utf-8") as f:
    #             for line in f:
    #                 if line.strip():  # Skip empty lines
    #                     data: Dict[str, str | List[str]] = json.loads(line)

    #                     kb_id: str = data.get("kb_id", "")
    #                     name: str = data.get("name", "").strip()
    #                     aliases: List[str] = data.get("aliases", [])

    #                     if name.lower() not in entity_map:
    #                         entity_map[name.lower()] = {
    #                             "kb_id": kb_id,
    #                             "name": name,
    #                             "aliases": set(aliases),
    #                         }

    #                     else:
    #                         entity_map[name.lower()]["aliases"].update(aliases)

    #     except json.JSONDecodeError as e:
    #         print(f"Invalid JSON in file {file_path.name}: {e}")
    #         continue
    #     except OSError as e:
    #         print(f"Error reading file {file_path.name}: {e}")
    #         continue

    # with open(entity_path, "w") as f:
    #     for _, value in entity_map.items():
    #         value["aliases"] = list(value["aliases"])
    #         f.write(json.dumps(value) + "\n")

    # Remove
    # Row
    # If
    # Value
    # of
    # Key
    # Empty

    # input_path: Path = kb_dir / "rel_train.jsonl"
    # valid_row: List[Dict[str, str | list]] = []

    # try:
    #     with open(input_path, "r", encoding="utf-8") as f:
    #         for line in f:
    #             if line.strip():  # Skip empty lines
    #                 data: Dict[str, str | list] = json.loads(line)

    #                 if data.get("relationships"):
    #                     valid_row.append(data)

    # except json.JSONDecodeError as e:
    #     print(f"Invalid JSON in file {input_path.name}: {e}")

    # except OSError as e:
    #     print(f"Error reading file {input_path.name}: {e}")

    # with open(input_path, "w") as f:
    #     for row in valid_row:
    #         f.write(json.dumps(row) + "\n")

    # Split
    # Multi
    # Rel
    # Into
    # Single
    # Rows

    # in_path: Path = arch_dir / "rel_train_avail.jsonl"
    # out_path: Path = kb_dir / "rel_train.jsonl"

    # rel_type_set: Set[Tuple[str, str]] = {
    #     ("ORG", "ORG"),
    #     ("ORG", "PRODUCT"),
    #     ("ORG", "GPE"),
    #     ("ORG", "PERSON"),
    #     ("PERSON", "PERSON"),
    #     ("PERSON", "PRODUCT"),
    #     ("PERSON", "ORG"),
    #     ("PERSON", "GPE"),
    #     ("PRODUCT", "ORG"),
    #     ("PRODUCT", "GPE"),
    #     ("GPE", "ORG"),
    #     ("GPE", "PERSON"),
    #     ("GPE", "GPE"),
    #     ("GPE", "PRODUCT"),
    # }

    # RELATIONSHIPS: Dict[Tuple[str, str], str] = {
    #     ("ORG", "ORG"): [
    #         "SUBSIDIARY_OF",  # Parent-subsidiary relationship
    #         "PARENT_OF",  # Reverse of subsidiary
    #         "ACQUIRED_BY",  # M&A - target company
    #         "ACQUIRED",  # M&A - acquiring company
    #         "MERGED_WITH",  # Merger partner
    #         "INVESTOR_IN",  # Corporate venture/investment
    #         "INVESTED_BY",  # Received investment
    #         "SUPPLIER_TO",  # Supply chain upstream
    #         "CUSTOMER_OF",  # Supply chain downstream
    #         "BUSINESS_PARTNER_WITH",  # Strategic partnership
    #         "COMPETITOR_OF",  # Market competitor
    #         "LICENSED_FROM",  # IP licensing
    #         "LICENSED_TO",  # IP licensing reverse
    #         "ANALYST_COVERING",  # Financial analyst covering the GPE
    #         "REGULATES",
    #         "REPORTS_TO",  # Organizational hierarchy
    #     ],
    #     ("ORG", "PRODUCT"): [
    #         "PRODUCES",  # Manufactures/develops
    #         "OWNS_BRAND",  # Brand ownership
    #         "SELLS",  # Retail/distribution
    #         "DISCONTINUED",  # Product discontinuation (negative signal)
    #         "LAUNCHED",  # New product launch (positive signal)
    #         "BUSINESS_PARTNER_WITH",  # Strategic partnership
    #     ],
    #     ("ORG", "GPE"): [
    #         "HEADQUARTERED_IN",  # Corporate HQ location
    #         "OPERATES_IN",  # Business operations presence
    #         "INCORPORATED_IN",  # Legal incorporation
    #         "EXPOSED_TO",  # Geographic risk exposure (sanctions, instability)
    #         "MANUFACTURES_IN",  # Production facilities
    #         "DERIVES_REVENUE_FROM",  # Revenue by geography
    #         "ANALYST_COVERING",  # Financial analyst covering the GPE
    #         "REPORTS_TO",  # Organizational hierarchy
    #     ],
    #     ("ORG", "PERSON"): [
    #         "ENDORSES",
    #         "COMPETITOR_OF",
    #         "BUSINESS_PARTNER_WITH",
    #         "ACQUIRED_BY",  # M&A - target company
    #         "OWNS_BRAND",  # Brand ownership
    #     ],  # Brand endorsement
    #     ("PERSON", "PERSON"): [
    #         "SPOUSE_OF",  # Family connections (insider trading risk)
    #         "BUSINESS_PARTNER_WITH",  # Co-investors/co-founders
    #         "REPORTS_TO",  # Organizational hierarchy
    #         "CO_WORKER_WITH",  # Current professional connections
    #         "PREVIOUSLY_WORKED_WITH",  # Past professional connections
    #         "COMPETITOR_OF",
    #     ],
    #     ("PERSON", "PRODUCT"): [
    #         "INVENTED",  # Product inventor
    #         "ENDORSES",  # Brand endorsement
    #         "USES",  # Public product usage
    #     ],
    #     ("PERSON", "ORG"): [
    #         "CEO_OF",  # Chief Executive Officer
    #         "CFO_OF",  # Chief Financial Officer
    #         "EXECUTIVE_OF",  # Other C-level/Suite executive
    #         "BOARD_MEMBER_OF",  # Board of Directors member
    #         "EMPLOYEE_OF",  # General employee
    #         "FOUNDER_OF",  # Company founder
    #         "INVESTOR_IN",  # Equity investor/shareholder
    #         "ANALYST_COVERING",  # Financial analyst covering the company
    #         "ADVISOR_TO",  # External advisor/consultant
    #         "MEMBER_OF",  # Legislative body member (Senator of Senate)
    #         "COMPETITOR_OF",
    #         "ENDORSES",
    #         "BUSINESS_PARTNER_WITH",
    #         "PREVIOUSLY_WORKED_WITH",  # Past professional connections
    #         "REPORTS_TO",  # Organizational hierarchy
    #         "USES",  # Public product usage
    #         "CUSTOMER_OF",
    #     ],
    #     ("PERSON", "GPE"): [
    #         "REPRESENTS",  # Politician represents constituency
    #         "ELECTED_FROM",  # Electoral constituency
    #         "RESIDES_IN",  # Place of residence
    #         "ANALYST_COVERING",  # Financial analyst covering the GPE
    #         "BORN_IN",  # Birthplace
    #         "NATIONAL_OF",  # Citizenship/nationality
    #         "BANNED_IN",
    #         "OPERATES_IN",
    #         "EMPLOYEE_OF",
    #         "COMPETITOR_OF",
    #     ],
    #     ("PRODUCT", "ORG"): [
    #         "CRITICAL_SUPPLIER_TO",  # Supply chain dependency
    #         "SOLE_SOURCE_FOR",  # Single-source dependency
    #         "BUSINESS_PARTNER_WITH",  # Strategic partnership
    #     ],
    #     ("PRODUCT", "GPE"): [
    #         "SOLD_IN",  # Market availability
    #         "BANNED_IN",  # Regulatory ban (negative signal)
    #         "APPROVED_IN",  # Regulatory approval (positive signal)
    #         "BUSINESS_PARTNER_WITH",  # Strategic partnership
    #     ],
    #     ("GPE", "ORG"): [
    #         "REGULATES",
    #         "TAXES",
    #         "CUSTOMER_OF",
    #     ],  # Regulatory jurisdiction  # Tax jurisdiction
    #     ("GPE", "PERSON"): [
    #         "REGULATES",
    #         "CUSTOMER_OF",
    #         "COMPETITOR_OF",
    #     ],  # Regulatory jurisdiction  # Tax jurisdiction
    #     ("GPE", "GPE"): ["DIPLOMACY", "COMPETITOR_OF"],
    #     ("GPE", "PRODUCT"): ["BUSINESS_PARTNER_WITH"],  # Strategic partnership
    # }

    # try:
    #     with open(in_path, "r", encoding="utf-8") as f_in, open(out_path, "w") as f_out:
    #         for line in f_in:
    #             if line.strip():  # Skip empty lines
    #                 data: Dict[str, str | list] = json.loads(line)

    #                 text: str = data.get("text", "")
    #                 relationships: list = data.get("relationships", [])

    #                 if relationships and text:
    #                     for rel in relationships:
    #                         chk = (rel[0][2], rel[1][2])

    #                         if chk in rel_type_set:
    #                             if rel[2] in RELATIONSHIPS.get(chk):
    #                                 temp = {"text": text, "rel": rel}
    #                                 f_out.write(json.dumps(temp) + "\n")
    #                             else:
    #                                 temp = {"text": text, "rel": rel}
    #                                 print(temp)
    #                         else:
    #                             temp = {"text": text, "rel": rel}
    #                             print(temp)

    # except json.JSONDecodeError as e:
    #     print(f"Invalid JSON in file {in_path.name}: {e}")

    # except OSError as e:
    #     print(f"Error reading file {in_path.name}: {e}")

    # Create
    # No
    # Relationship
    # Example

    load_path: Path = kb_dir / "rel_train.jsonl"
    in_path: Path = arch_dir / "ner_out.jsonl"
    out_path: Path = kb_dir / "rel_train.jsonl"

    text_set: Set[str] = set()

    rel_type_set: Set[Tuple[str, str]] = {
        ("ORG", "ORG"),
        ("ORG", "PRODUCT"),
        ("ORG", "GPE"),
        ("ORG", "PERSON"),
        ("PERSON", "PERSON"),
        ("PERSON", "PRODUCT"),
        ("PERSON", "ORG"),
        ("PERSON", "GPE"),
        ("PRODUCT", "ORG"),
        ("PRODUCT", "GPE"),
        ("GPE", "ORG"),
        ("GPE", "PERSON"),
        ("GPE", "GPE"),
        ("GPE", "PRODUCT"),
    }

    rel_set: Set[str] = {
        "SUBSIDIARY_OF",  # Parent-subsidiary relationship
        "PARENT_OF",  # Reverse of subsidiary
        "ACQUIRED_BY",  # M&A - target company
        "ACQUIRED",  # M&A - acquiring company
        "MERGED_WITH",  # Merger partner
        "INVESTOR_IN",  # Corporate venture/investment
        "INVESTED_BY",  # Received investment
        "SUPPLIER_TO",  # Supply chain upstream
        "CUSTOMER_OF",  # Supply chain downstream
        "BUSINESS_PARTNER_WITH",  # Strategic partnership
        "COMPETITOR_OF",  # Market competitor
        "LICENSED_FROM",  # IP licensing
        "LICENSED_TO",  # IP licensing reverse
        "ANALYST_COVERING",  # Financial analyst covering the GPE
        "REGULATES",
        "REPORTS_TO",  # Organizational hierarchy
        "PRODUCES",  # Manufactures/develops
        "OWNS_BRAND",  # Brand ownership
        "SELLS",  # Retail/distribution
        "DISCONTINUED",  # Product discontinuation (negative signal)
        "LAUNCHED",  # New product launch (positive signal)
        "BUSINESS_PARTNER_WITH",  # Strategic partnership
        "HEADQUARTERED_IN",  # Corporate HQ location
        "OPERATES_IN",  # Business operations presence
        "INCORPORATED_IN",  # Legal incorporation
        "EXPOSED_TO",  # Geographic risk exposure (sanctions, instability)
        "MANUFACTURES_IN",  # Production facilities
        "DERIVES_REVENUE_FROM",  # Revenue by geography
        "ANALYST_COVERING",  # Financial analyst covering the GPE
        "REPORTS_TO",  # Organizational hierarchy
        "ENDORSES",
        "COMPETITOR_OF",
        "BUSINESS_PARTNER_WITH",
        "ACQUIRED_BY",  # M&A - target company
        "OWNS_BRAND",  # Brand ownership
        "SPOUSE_OF",  # Family connections (insider trading risk)
        "BUSINESS_PARTNER_WITH",  # Co-investors/co-founders
        "REPORTS_TO",  # Organizational hierarchy
        "CO_WORKER_WITH",  # Current professional connections
        "PREVIOUSLY_WORKED_WITH",  # Past professional connections
        "COMPETITOR_OF",
        "INVENTED",  # Product inventor
        "ENDORSES",  # Brand endorsement
        "USES",  # Public product usage
        "CEO_OF",  # Chief Executive Officer
        "CFO_OF",  # Chief Financial Officer
        "EXECUTIVE_OF",  # Other C-level/Suite executive
        "BOARD_MEMBER_OF",  # Board of Directors member
        "EMPLOYEE_OF",  # General employee
        "FOUNDER_OF",  # Company founder
        "INVESTOR_IN",  # Equity investor/shareholder
        "ANALYST_COVERING",  # Financial analyst covering the company
        "ADVISOR_TO",  # External advisor/consultant
        "MEMBER_OF",  # Legislative body member (Senator of Senate)
        "COMPETITOR_OF",
        "ENDORSES",
        "BUSINESS_PARTNER_WITH",
        "PREVIOUSLY_WORKED_WITH",  # Past professional connections
        "REPORTS_TO",  # Organizational hierarchy
        "USES",  # Public product usage
        "CUSTOMER_OF",
        "REPRESENTS",  # Politician represents constituency
        "ELECTED_FROM",  # Electoral constituency
        "RESIDES_IN",  # Place of residence
        "ANALYST_COVERING",  # Financial analyst covering the GPE
        "BORN_IN",  # Birthplace
        "NATIONAL_OF",  # Citizenship/nationality
        "BANNED_IN",
        "OPERATES_IN",
        "EMPLOYEE_OF",
        "COMPETITOR_OF",
        "CRITICAL_SUPPLIER_TO",  # Supply chain dependency
        "SOLE_SOURCE_FOR",  # Single-source dependency
        "BUSINESS_PARTNER_WITH",  # Strategic partnership
        "SOLD_IN",  # Market availability
        "BANNED_IN",  # Regulatory ban (negative signal)
        "APPROVED_IN",  # Regulatory approval (positive signal)
        "BUSINESS_PARTNER_WITH",
        "REGULATES",
        "TAXES",
        "CUSTOMER_OF",
        "REGULATES",
        "CUSTOMER_OF",
        "COMPETITOR_OF",
        "DIPLOMACY",
        "COMPETITOR_OF",
        "BUSINESS_PARTNER_WITH",
    }

    found_rel: set = set()

    try:
        with open(load_path, "r", encoding="utf-8") as f_in:
            for line in f_in:
                if line.strip():  # Skip empty lines
                    data: Dict[str, str | list] = json.loads(line)

                    text_set.add(data.get("text", ""))
                    found_rel.add(data.get("rel")[2])

        counter = 0
        with open(in_path, "r", encoding="utf-8") as f_in, open(out_path, "a") as f_out:
            for line in f_in:
                if line.strip():  # Skip empty lines
                    data: Dict[str, str | list] = json.loads(line)

                    text = data.get("text", "")
                    if text not in text_set:
                        entities: List[dict] = data.get("entities")

                        for pair in combinations(entities, 2):
                            chk = (pair[0]["type"], pair[1]["type"])

                            if chk in rel_type_set:
                                a = pair[0]
                                b = pair[1]

                                rel = [
                                    [a["name"], a["id"], a["type"], a["start"], a["end"]],
                                    [b["name"], b["id"], b["type"], b["start"], b["end"]],
                                    "NO_RELATION",
                                ]
                                temp = {"text": text, "rel": rel}

                                f_out.write(json.dumps(temp) + "\n")

                                counter += 1
                                break

                        if counter >= 100:
                            break

    except json.JSONDecodeError as e:
        print(f"Invalid JSON in file {in_path.name}: {e}")

    except OSError as e:
        print(f"Error reading file {in_path.name}: {e}")

    # temp = []
    # tt = []
    # for i in list(rel_set):
    #     if i not in found_rel:
    #         temp.append(i)
    # for i in list(found_rel):
    #     if i not in rel_set:
    #         tt.append(i)

    # print(temp)
    # print(tt)

    # Combine
    # Entries
    # With
    # Brackets
    # Most Likely Indicating
    # Country

    # entity_path: Path = kb_dir / "entity" / "entity_222.jsonl"
    # print(f"Consolidating entries by brackets of file : {entity_path}")

    # def has_valid_brackets(text):
    #     return bool(re.search(bracket_pattern, text))

    # def remove_bracketed_content(text):
    #     # Pattern ensures at least one non-whitespace character inside brackets
    #     return re.sub(bracket_pattern, "", text)

    # untouched_entities: List[Dict[str, Any]] = []
    # grouped_entities: Dict[str, Dict[str, str | set]] = {}

    # try:
    #     with open(entity_path, "r", encoding="utf-8") as f:
    #         for line in f:
    #             if line.strip():  # Skip empty lines
    #                 data: Dict[str, Any] = json.loads(line)
    #                 name: str = data.get("name", "")
    #                 aliases: List[str] = data.get("aliases", [])

    #                 if not has_valid_brackets(name):
    #                     stripped_name = name.lower().strip()
    #                     clean_name = name.strip()
    #                     # untouched_entities.append(data)
    #                     # continue
    #                 elif has_valid_brackets(name):
    #                     stripped_name: str = remove_bracketed_content(name).lower().strip()
    #                     clean_name: str = remove_bracketed_content(name).strip()

    #                 if stripped_name in grouped_entities:
    #                     grouped_entities[stripped_name]["name"] = clean_name
    #                     grouped_entities[stripped_name]["aliases"].update(aliases)

    #                 else:
    #                     kb_id: str = data.get("kb_id", "")

    #                     grouped_entities[stripped_name] = {}
    #                     grouped_entities[stripped_name]["kb_id"] = kb_id
    #                     grouped_entities[stripped_name]["name"] = name.strip()
    #                     grouped_entities[stripped_name]["aliases"] = set(aliases)
    #                     grouped_entities[stripped_name]["aliases"].add(stripped_name)

    # except Exception as e:
    #     print(f"Unexpected error loading entities from {entity_path}: {e}")

    # print('Finish loading file. Saving file.')
    # try:
    #     with open(entity_path, "w", encoding="utf-8") as f:
    #         # for entity in untouched_entities:
    #         #     f.write(json.dumps(entity) + "\n")

    #         for _, entity in grouped_entities.items():
    #             data = {
    #                 "kb_id": entity["kb_id"],
    #                 "name": entity["name"],
    #                 "aliases": list(entity["aliases"]),
    #             }

    #             f.write(json.dumps(data) + "\n")

    # except Exception as e:
    #     print(f"Unexpected error storing entities to {entity_path}: {e}")

    # Combine
    # By
    # Checking
    # If
    # Substring in Name

    # entity_path: Path = kb_dir / "entity" / "entity_1.jsonl"
    # print(f"Consolidating entries by name : {entity_path}")

    # def sub_in_name(text) -> str | None:
    #     sub = [
    #         "United Nations",
    #         "Tatra",
    #         "UFC",
    #         "AXA",
    #         "Tesla",
    #         "Volkswagen",
    #         "Bosch",
    #         "Siemens",
    #         "Samsung",
    #         "Mondelez",
    #         "Canon",
    #         "Goodyear",
    #         "Morris Plan",
    #         "Google",
    #         "Facebook",
    #         "NVIDIA",
    #         "Microsoft",
    #         "Amazon",
    #         "OpenAI",
    #         "Berkshire Hathaway",
    #         "Boeing",
    #         "Netflix",
    #         "Walt Disney",
    #         "Accolade CZ",
    #         "Red Hat",
    #         "Volvo",
    #         "Mitsubishi",
    #         "Chase",
    #         "HSBC",
    #         "Fujitsu",
    #     ]

    #     for i in sub:
    #         if i.lower() in text.lower():
    #             return i

    #     return None

    # untouched_entities: List[Dict[str, Any]] = []
    # grouped_entities: Dict[str, Dict[str, str | set]] = {}

    # try:
    #     with open(entity_path, "r", encoding="utf-8") as f:
    #         for line in f:
    #             if line.strip():  # Skip empty lines
    #                 data: Dict[str, Any] = json.loads(line)
    #                 name: str = data.get("name", "")

    #                 sub: str | None = sub_in_name(name)
    #                 if sub:
    #                     sub = sub.strip()
    #                     aliases: List[str] = data.get("aliases", [])
    #                     if sub not in grouped_entities:
    #                         kb_id: str = data.get("kb_id", "")
    #                         grouped_entities[sub] = {}
    #                         grouped_entities[sub]["kb_id"] = kb_id
    #                         grouped_entities[sub]["aliases"] = set(aliases)
    #                         grouped_entities[sub]["aliases"].add(sub.lower())

    #                     else:
    #                         grouped_entities[sub]["aliases"].update(aliases)

    #                 else:
    #                     untouched_entities.append(data)

    # except Exception as e:
    #     print(f"Unexpected error loading entities from {entity_path}: {e}")

    # print("Finish loading file. Saving file.")
    # try:
    #     with open(entity_path, "w", encoding="utf-8") as f:
    #         for entity in untouched_entities:
    #             f.write(json.dumps(entity) + "\n")

    #         for key, entity in grouped_entities.items():
    #             data = {"kb_id": entity["kb_id"], "name": key, "aliases": list(entity["aliases"])}

    #             f.write(json.dumps(data) + "\n")

    # except Exception as e:
    #     print(f"Unexpected error storing entities to {entity_path}: {e}")

    # Find
    # Top
    # Most
    # Frequent
    # Word
    # In
    # Name

    # entity_path: Path = kb_dir / "entity" / "entity_21.jsonl"

    # def extract_words_from_record(data: dict) -> List[str]:
    #     """
    #     Extract words from a specific hard-coded key in the JSON record.

    #     🔧 CHANGE THE KEY HERE: Currently set to "name"
    #     """
    #     TARGET_KEY = "name"  # ← Change this to target a different key

    #     words = []

    #     if TARGET_KEY in data:
    #         value = data[TARGET_KEY]

    #         if isinstance(value, str):
    #             words = extract_words_from_text(value)
    #         elif isinstance(value, list):
    #             for item in value:
    #                 if isinstance(item, str):
    #                     words.extend(extract_words_from_text(item))

    #     return words

    # def extract_words_from_text(text: str) -> List[str]:
    #     """Extract and normalize words from text."""
    #     if not isinstance(text, str):
    #         return []

    #     text = text.lower().strip()
    #     words = re.findall(r'\b\w+\b', text)

    #     return words

    # def get_most_frequent_words(jsonl_path: str, top_n: int = 10) -> List[Tuple[str, int]]:
    #     """
    #     Read JSONL file and return most frequent words.
    #     Uses the hard-coded key from extract_words_from_record().
    #     """
    #     all_words = []
    #     skipped_records = 0

    #     with open(jsonl_path, 'r', encoding='utf-8') as f:
    #         for line_num, line in enumerate(f, 1):
    #             line = line.strip()
    #             if not line:
    #                 continue

    #             try:
    #                 data = json.loads(line)
    #                 words = extract_words_from_record(data)

    #                 if words:
    #                     all_words.extend(words)
    #                 else:
    #                     skipped_records += 1

    #             except json.JSONDecodeError as e:
    #                 print(f"Warning: Invalid JSON on line {line_num}: {e}")
    #                 continue

    #     if skipped_records > 0:
    #         print(f"Note: {skipped_records} record(s) skipped (missing or empty target key)")

    #     word_counts = Counter(all_words)
    #     return word_counts.most_common(top_n)

    # top_words = get_most_frequent_words(entity_path, top_n=1000)

    # print(f"Top 20 Most Frequent Words:\n")
    # print(f"{'Rank':<6}{'Word':<20}{'Count':<10}")
    # print("-" * 36)

    # for rank, (word, count) in enumerate(top_words, 1):
    #     print(f"{rank:<6}{word:<20}{count:<10}")


except Exception as e:
    print(f"Unexpected error : {e}")
