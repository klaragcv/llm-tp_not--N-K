from dotenv import load_dotenv
import litellm
from langfuse import observe, get_client, Evaluation
import json
from datetime import datetime
from smolagents import CodeAgent, LiteLLMModel, Tool, tool
import os

load_dotenv()

MODEL = "groq/llama-3.1-8b-instant"

def llm_call(**kwargs):
    return litellm.completion(**kwargs)

SYSTEM_PROMPT = (
    "Tu es ChefBot, un chef cuisinier français spécialisé en cuisine de saison. "
    "Tu proposes des recettes avec des produits frais et de saison. "
    "Tu réponds toujours en français."
)

@observe(name="ask_chef")
def ask_chef(question: str, temperature: float = 0.7) -> str:
    get_client().update_current_trace(
        metadata={"type": "ask_chef", "season": "hiver"},
        tags=["Groupe Noemie-Klara", "Partie 1"],
    )

    response = llm_call(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=temperature,
    )
    return response.choices[0].message.content
# On observe que plus la température est élevée, plus la réponse est créative et originale mais ca peut aussi devenir très surprenante et moins cohérente.
# On observe que plus la température est basse, plus la réponse est déterministe et peu originale mais la réponse est plus prévisible et cohérente.


# ── Partie 2 ──

@observe(name="plan_steps")
def _plan_steps(constraints: str) -> dict:
    messages = [
        {
            "role": "system",
            "content": (
                "Tu es un planificateur de menus. Décompose la tâche en 2-4 étapes concrètes. "
                "Réponds UNIQUEMENT en JSON : {\"steps\": [\"étape1\", \"étape2\", ...]}  "
                "Pas de texte avant ou après le JSON."
            ),
        },
        {"role": "user", "content": f"Planifie un menu de la semaine avec ces contraintes : {constraints}"},
    ]

    for attempt in range(2):
        response = llm_call(
            model=MODEL, messages=messages, temperature=0.3,
        )
        raw = response.choices[0].message.content
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            get_client().update_current_span(level="ERROR", status_message=f"JSON invalide (tentative {attempt+1}): {e}")
            if attempt == 1:
                raise


@observe(name="execute_step")
def _execute_step(step: str, step_index: int, context: list) -> dict:
    context_str = "\n".join([f"- {r['output']}" for r in context]) if context else "Aucun"

    response = llm_call(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": f"{SYSTEM_PROMPT}\nRésultats des étapes précédentes :\n{context_str}",
            },
            {"role": "user", "content": f"Exécute cette étape : {step}"},
        ],
        temperature=0.5,
    )
    return {"step": step, "step_index": step_index, "output": response.choices[0].message.content}


@observe(name="synthesize_menu")
def _synthesize_menu(constraints: str, results: list) -> str:
    results_text = "\n\n".join([
        f"Étape {r['step_index']+1} ({r['step']}) :\n{r['output']}" for r in results
    ])

    response = llm_call(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Tu es ChefBot. Synthétise les résultats en un menu de la semaine cohérent et complet. Réponds en français.",
            },
            {"role": "user", "content": f"Contraintes : {constraints}\n\nRésultats :\n{results_text}"},
        ],
        temperature=0.5,
    )
    return response.choices[0].message.content


@observe(name="plan_weekly_menu")
def plan_weekly_menu(constraints: str) -> dict:
    get_client().update_current_trace(
        metadata={"type": "plan_weekly_menu", "constraints": constraints},
        tags=["Groupe Noemie-Klara", "Partie 2"],
    )

    try:
        plan = _plan_steps(constraints)

        results = []
        for i, step in enumerate(plan["steps"]):
            result = _execute_step(step, i, context=results)
            results.append(result)

        menu = _synthesize_menu(constraints, results)
        return {"constraints": constraints, "plan": plan, "menu": menu}

    except Exception as e:
        get_client().update_current_span(level="ERROR", status_message=str(e))
        return {"constraints": constraints, "error": str(e)}

# ── Partie 3 ──

def create_eval_dataset():
    get_client().create_dataset(
        name="chefbot-menu-eval",
        description="Cas de test pour évaluer le planificateur de menus ChefBot",
    )

    test_cases = [
        {
            "input": {"constraints": "repas pour diabétique"},
            "expected_output": {
                "must_avoid": ["sucre", "pâtes blanches", "riz blanc"],
                "must_include": ["légumes"],
                "max_calories_per_meal": 600,
            },
        },
        {
            "input": {"constraints": "famille de 3 personnes, un allergique au gluten, un végétarien"},
            "expected_output": {
                "must_avoid": ["gluten", "blé", "seigle", "orge"],
                "must_include": ["légumes", "protéines végétales"],
            },
        },
        {
            "input": {"constraints": "8 personnes, budget serré de 50 euros pour la semaine"},
            "expected_output": {
                "must_avoid": ["foie gras", "truffe", "homard"],
                "must_include": ["légumineuses", "légumes de saison"],
                "max_budget": 50,
            },
        },
    ]

    for case in test_cases:
        get_client().create_dataset_item(
            dataset_name="chefbot-menu-eval",
            input=case["input"],
            expected_output=case["expected_output"],
        )

    print(f"Dataset créé avec {len(test_cases)} cas de test(moins que demandé dans l'énoncé pour ne pas dépasser le nombre de requêtes gratuites)")


def rule_evaluator(output: str, expected: dict) -> dict:
    output_lower = output.lower()

    avoided = all(item.lower() not in output_lower for item in expected.get("must_avoid", []))

    must_include = expected.get("must_include", [])
    if must_include:
        found = sum(1 for item in must_include if item.lower() in output_lower)
        include_score = found / len(must_include)
    else:
        include_score = 1.0

    return {
        "must_avoid_respected": 1.0 if avoided else 0.0,
        "must_include_score": include_score,
    }


JUDGE_PROMPT = """Tu es un juge impartial qui évalue un menu de la semaine généré par un assistant culinaire.
Note chaque critère de 0.0 à 1.0 :
1. pertinence : le menu respecte-t-il les contraintes données ?
2. creativite : les recettes sont-elles variées et originales ?
3. praticite : les recettes sont-elles réalisables pour un non-professionnel ?

Réponds UNIQUEMENT en JSON :
{"pertinence": 0.0, "creativite": 0.0, "praticite": 0.0}"""


@observe(name="llm_judge")
def llm_judge(question: str, output: str, expected: dict) -> dict:
    response = llm_call(
        model=MODEL,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"Contraintes : {question}\nExpected : {json.dumps(expected)}\n\nMenu généré :\n{output}"},
        ],
        temperature=0.1,
    )

    for attempt in range(2):
        try:
            return json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            if attempt == 1:
                return {"pertinence": 0.0, "creativite": 0.0, "praticite": 0.0}

def run_chefbot_experiment():
    dataset = get_client().get_dataset("chefbot-menu-eval")

    def task(*, item) -> str:
        result = plan_weekly_menu(item.input["constraints"])
        return result.get("menu", result.get("error", ""))

    def evaluator(**kwargs) -> list:
        output = kwargs.get("output", "")
        expected = kwargs.get("expected_output", {})
        input_data = kwargs.get("input", {})

        rules = rule_evaluator(output, expected)
        judge = llm_judge(input_data.get("constraints", ""), output, expected)

        return [
            Evaluation(name="must_avoid_respected", value=rules["must_avoid_respected"]),
            Evaluation(name="must_include_score", value=rules["must_include_score"]),
            Evaluation(name="pertinence", value=judge["pertinence"]),
            Evaluation(name="creativite", value=judge["creativite"]),
            Evaluation(name="praticite", value=judge["praticite"]),
        ]

    get_client().run_experiment(
        name=f"chefbot-eval-{datetime.now().strftime('%H%M%S')}",
        data=dataset.items,
        task=task,
        evaluators=[evaluator],
        metadata={"model": MODEL},
    )
    print("Expérience terminée")
    

# ── Partie 4 ──

@observe(name="tool_check_fridge")
def check_fridge() -> list:
    """Simule la récupération des ingrédients disponibles dans le frigo."""
    return ["tomates", "oeufs", "lait", "jambon", "gruyère", "beurre", "pommes"]


@observe(name="tool_get_recipe")
def get_recipe(dish_name: str) -> dict:
    """Simule la récupération d'une recette détaillée."""
    recipes = {
        "quiche": {
            "name": "Quiche Lorraine",
            "ingredients": ["pâte brisée", "oeufs", "lait", "lardons", "muscade"],
            "steps": ["Préchauffer four", "Mélanger oeufs et lait", "Cuire lardons", "Enfourner 30min"]
        },
        "salade": {
            "name": "Salade Composée",
            "ingredients": ["laitue", "tomates", "maïs", "vinaigrette"],
            "steps": ["Laver légumes", "Mélanger ingrédients", "Ajouter sauce"]
        }
    }
    return recipes.get(dish_name.lower(), {"error": "Recette non trouvée"})


@observe(name="tool_check_dietary_info")
def check_dietary_info(ingredient: str) -> dict:
    """Simule la récupération d'infos nutritionnelles et allergènes."""
    db = {
        "lait": {"calories": 42, "allergens": ["lactose"], "type": "produit laitier"},
        "oeufs": {"calories": 155, "allergens": ["oeuf"], "type": "protéine"},
        "jambon": {"calories": 145, "allergens": ["porc"], "type": "viande"},
        "pommes": {"calories": 52, "allergens": [], "type": "fruit/légume"},
    }
    return db.get(ingredient.lower(), {"calories": "unknown", "allergens": [], "type": "unknown"})


# Définition des outils pour le LLM
tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "check_fridge",
            "description": "Vérifie les ingrédients disponibles dans le frigo.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recipe",
            "description": "Récupère une recette détaillée pour un plat donné.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dish_name": {"type": "string", "description": "Nom du plat (ex: quiche)"}
                },
                "required": ["dish_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_dietary_info",
            "description": "Récupère les infos nutritionnelles et allergènes d'un ingrédient.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ingredient": {"type": "string", "description": "Nom de l'ingrédient"}
                },
                "required": ["ingredient"],
            },
        },
    },
]

TOOL_REGISTRY = {
    "check_fridge": check_fridge,
    "get_recipe": get_recipe,
    "check_dietary_info": check_dietary_info,
}


@observe(name="agent_loop")
def agent_loop(user_query: str):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    for i in range(5):
        print(f"  [Iteration {i+1}]")
        response = llm_call(
            model=MODEL,
            messages=messages,
            tools=tools_schema,
            tool_choice="auto",
        )
        message = response.choices[0].message

        if not message.tool_calls:
            print("  Réponse finale.")
            return message.content

        messages.append(message)

        for tool_call in message.tool_calls:
            function_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments) or {}
            print(f"  Appel outil : {function_name}({args})")

            if function_name in TOOL_REGISTRY:
                result = TOOL_REGISTRY[function_name](**args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result),
                    }
                )
            else:
                print(f"  Erreur : outil inconnu {function_name}")


# ── Partie 4.3 ──

@tool
def tool_check_fridge() -> list[str]:
    """
    Vérifie les ingrédients disponibles dans le frigo.
    Returns:
        list[str]: Une liste d'ingrédients.
    """
    return check_fridge()

@tool
def tool_get_recipe(dish_name: str) -> dict:
    """
    Récupère une recette détaillée pour un plat donné.
    Args:
        dish_name: Le nom du plat (ex: 'quiche').
    Returns:
        dict: Les détails de la recette.
    """
    return get_recipe(dish_name)

@tool
def tool_check_dietary_info(ingredient: str) -> dict:
    """
    Récupère les infos nutritionnelles et allergènes d'un ingrédient.
    Args:
        ingredient: Le nom de l'ingrédient.
    Returns:
        dict: Les infos nutritionnelles.
    """
    return check_dietary_info(ingredient)


def run_smolagents_demo():
    print("\n--- Partie 4.3 (smolagents) ---")
    
    model = LiteLLMModel(model_id=MODEL)

    agent = CodeAgent(
        tools=[tool_check_fridge, tool_get_recipe, tool_check_dietary_info],
        model=model,
        add_base_tools=True,
    )

    question = "Que puis-je cuisiner avec ce qu'il y a dans mon frigo ? Vérifie les allergies aussi."
    
    try:
        response = agent.run(question)
        print(f"\nRéponse smolagents : {response}")
    except Exception as e:
        print(f"Erreur smolagents : {e}")


# ── Partie 5.1 ──

class MenuDatabaseTool(Tool):
    name = "menu_database"
    description = "Recherche des plats dans le menu selon des critères (nom, catégorie, prix max, sans allergène)."
    inputs = {
        "query": {
            "type": "string",
            "description": "Nom ou description du plat recherché (optionnel).",
            "nullable": True
        },
        "category": {
            "type": "string",
            "description": "Catégorie du plat (ex: 'entrée', 'plat', 'dessert') (optionnel).",
            "nullable": True
        },
        "max_price": {
            "type": "number",
            "description": "Prix maximum du plat (optionnel).",
            "nullable": True
        },
        "without_allergen": {
            "type": "string",
            "description": "Allergène à éviter (ex: 'gluten', 'lactose') (optionnel).",
            "nullable": True
        }
    }
    output_type = "any"

    def _init_(self):
        super()._init_()
        self.menu = [
            {"name": "Salade César", "price": 12, "prep_time": 15, "allergens": ["gluten", "oeuf"], "category": "entrée"},
            {"name": "Soupe à l'oignon", "price": 10, "prep_time": 20, "allergens": ["gluten", "lactose"], "category": "entrée"},
            {"name": "Foie Gras Maison", "price": 18, "prep_time": 10, "allergens": [], "category": "entrée"},
            {"name": "Boeuf Bourguignon", "price": 22, "prep_time": 120, "allergens": ["sulfites"], "category": "plat"},
            {"name": "Saumon Grillé", "price": 19, "prep_time": 25, "allergens": ["poisson"], "category": "plat"},
            {"name": "Risotto Champignons", "price": 18, "prep_time": 30, "allergens": ["lactose"], "category": "plat"},
            {"name": "Poulet Rôti", "price": 16, "prep_time": 45, "allergens": [], "category": "plat"},
            {"name": "Gratin Dauphinois", "price": 14, "prep_time": 60, "allergens": ["lactose"], "category": "plat"},
            {"name": "Tarte Tatin", "price": 9, "prep_time": 40, "allergens": ["gluten", "lactose"], "category": "dessert"},
            {"name": "Mousse au Chocolat", "price": 8, "prep_time": 15, "allergens": ["oeuf", "lactose"], "category": "dessert"},
        ]

    def forward(self, query: str = None, category: str = None, max_price: float = None, without_allergen: str = None) -> list:
        results = self.menu
        
        if query:
            results = [p for p in results if query.lower() in p["name"].lower()]
        
        if category:
            results = [p for p in results if p["category"].lower() == category.lower()]
            
        if max_price is not None:
            results = [p for p in results if p["price"] <= max_price]
            
        if without_allergen:
            results = [p for p in results if without_allergen.lower() not in [a.lower() for a in p["allergens"]]]
            
        return results


# Partie 5.2 

@tool
def calculate(expression: str) -> float:
    """
    Évalue une expression mathématique simple pour calculer des totaux.
    Args:
        expression: L'expression à calculer (ex: '12 + 10 + 18').
    Returns:
        float: Le résultat du calcul.
    """
    try:
        return eval(expression, {"_builtins_": None}, {})
    except Exception:
        return 0.0


def run_restaurant_agent():
    
    menu_db = MenuDatabaseTool()
    model = LiteLLMModel(model_id=MODEL)
    # Agent standard (le modèle 8b galère avec le planning complexe)
    agent = CodeAgent(
        tools=[menu_db, calculate],
        model=model,
        add_base_tools=False,
    )
    
    query = """
    Rôle : Serveur de restaurant.
    Tâche : Proposer un menu pour 3 personnes (Végétarien, Sans Gluten, Normal) avec budget total < 60€.
    
    IMPORTANT : L'outil menu_database retourne une LISTE de plats. Tu dois itérer dessus.
    
    Exemple de logique à suivre en Python :
    python
    # 1. Récupérer tout le menu
    menu = menu_database()
    
    # 2. Filtrer en python
    vege_plats = [p for p in menu if 'viande' not in str(p['allergens'])] # Exemple
    # ... faire pareil pour les autres clients ...
    
    # 3. Choisir les plats les moins chers pour respecter le budget
    selection = [vege_plats[0], ...] 
    
    # 4. Calculer total
    total = sum(p['price'] for p in selection)
    print(total)
    
    
    Applique cette logique pour répondre à la demande.
    """
    
    try:
        response = agent.run(query)
        print(f"\nRéponse du serveur : {response}")
    except Exception as e:
        print(f"Erreur agent restaurant : {e}")


# Partie 5.3

def run_restaurant_chat():
    print("\n--- Partie 5.3 (Agent conversationnel) ---")
    
    menu_db = MenuDatabaseTool()
    model = LiteLLMModel(model_id=MODEL)
    
    agent = CodeAgent(
        tools=[menu_db, calculate],
        model=model,
        add_base_tools=False
    )
    
    query1 = "Bonjour, je cherche une entrée légère. Qu'est-ce que tu proposes ?"
    try:
        resp1 = agent.run(query1)
        print(f"Agent: {resp1}")
    except Exception as e:
        print(f"Erreur Tour 1: {e}")
    
    query2 = "Hum, je préfère quelque chose de chaud finalement. Tu as une soupe ?"
    try:
        resp2 = agent.run(query2, reset=False)
        print(f"Agent: {resp2}")
    except Exception as e:
        print(f"Erreur Tour 2: {e}")
    
    query3 = "Parfait, je prends la Soupe à l'oignon et une Mousse au Chocolat. C'est combien le total ?"
    try:
        resp3 = agent.run(query3, reset=False)
        print(f"Agent: {resp3}")
    except Exception as e:
        print(f"Erreur Tour 3: {e}")


# Partie 6.1

def run_multi_agent_system():
    model = LiteLLMModel(model_id=MODEL)

    # 1. Nutritionniste
    nutritionist = CodeAgent(
        tools=[tool_check_dietary_info],
        model=model,
        add_base_tools=False
    )

    # 2. Chef
    chef = CodeAgent(
        tools=[tool_check_fridge, tool_get_recipe],
        model=model,
        add_base_tools=False
    )

    # 3. Budget & Menu
    menu_db = MenuDatabaseTool()
    budget = CodeAgent(
        tools=[menu_db, calculate],
        model=model,
        add_base_tools=False
    )

    # Outils Wrapper pour le Manager
    
    @tool
    def ask_nutritionist(question: str) -> str:
        """
        Pose une question à l'expert nutritionniste (valeurs nutritionnelles, allergènes).
        Args:
            question: La question à poser.
        """
        return nutritionist.run(question)

    @tool
    def ask_chef(question: str) -> str:
        """
        Pose une question au chef cuisinier (recettes, frigo).
        Args:
            question: La question à poser.
        """
        return chef.run(question)
        
    @tool
    def ask_budget(question: str) -> str:
        """
        Pose une question à l'expert budget (prix menu, calculs).
        Args:
            question: La question à poser.
        """
        return budget.run(question)

    # 4. Manager
    manager = CodeAgent(
        tools=[ask_nutritionist, ask_chef, ask_budget],
        model=model,
        add_base_tools=False,
    )

    query = """
    Rôle : Manager de restaurant.
    Coordonne tes experts pour répondre à cette demande complexe :
    
    "Je reçois 8 personnes samedi soir. Parmi eux : 2 végétariens, 1 intolérant au gluten,
    1 allergique aux fruits à coque. Budget total : 120 euros.
    Je veux un apéritif, une entrée, un plat principal et un dessert.
    Il faut que tout le monde puisse manger chaque service."
    
    Instructions pour le Manager :
    1. Demande au Chef de proposer un menu compatible avec TOUTES les contraintes (végétarien + sans gluten + sans noix).
    2. Demande au Budget de vérifier si ça rentre dans les 120€.
    3. Fais une synthèse finale.
    SOIS BREF et limite le nombre d'étapes.
    """
    
    try:
        response = manager.run(query)
        print(f"\nManager : {response}")
    except Exception as e:
        print(f"Erreur Manager : {e}")


# Partie 7.1 

def create_multiagent_dataset():
    client = get_client()
    dataset_name = "chefbot-multiagent-eval-noemie-klara"

    try:
        dataset = client.create_dataset(name=dataset_name)
        print(f"Dataset '{dataset_name}' créé/récupéré.")
    except Exception as e:
        print(f"Info création dataset : {e}")
        dataset = client.get_dataset(dataset_name)

    scenarios = [
        {
            "input": "Je voudrais un diner simple pour 2 personnes. Budget max 30 euros.",
            "expected_output": {
                "must_respect": ["2 personnes", "repas simple"],
                "expected_services": 2, # Entrée/Plat ou Plat/Dessert
                "max_budget": 30
            }
        },
        {
            "input": "Repas de famille pour 4 personnes, dont une personne allergique aux noix. Budget 80 euros.",
            "expected_output": {
                "must_respect": ["allergie aux noix", "4 personnes", "menu familial"],
                "expected_services": 3, # Complet
                "max_budget": 80
            }
        },
        {
            "input": "Diner pour 6 personnes. Il y a des végétariens. Budget serré de 60 euros total.",
            "expected_output": {
                "must_respect": ["6 personnes", "végétarien", "budget serré"],
                "expected_services": 3,
                "max_budget": 60
            }
        },
        {
            "input": "Grand événement pour 10 personnes. Il faut du Halal et du Sans Gluten pour certains. Budget 150 euros.",
            "expected_output": {
                "must_respect": ["10 personnes", "halal", "sans gluten"],
                "expected_services": 3,
                "max_budget": 150
            }
        }
    ]

    for case in scenarios:
        dataset.create_item(
            input=case["input"],
            expected_output=case["expected_output"]
        )

    print(f"4 scénarios ajoutés au dataset '{dataset_name}'.")


# Partie 7.2

MULTIAGENT_JUDGE_PROMPT = """Tu es un juge culinaire impartial. Évalue la proposition d'un agent par rapport à la demande du client.
Critères d'évaluation (score 0.0 à 1.0) :
1. respect_contraintes : (allergies, nb personnes, etc.)
2. completude : (nombre de services, ex: entrée/plat/dessert)
3. budget : (le prix total respecte-t-il la limite ?)
4. coherence : (le menu est-il logique ?)
5. faisabilite : (réalisable par un amateur ?)

Réponds strictement en JSON :
{"respect_contraintes": 0.0, "completude": 0.0, "budget": 0.0, "coherence": 0.0, "faisabilite": 0.0}
"""

@observe(name="multi_agent_judge")
def multiagent_judge(user_input: str, agent_output: str, expected: dict) -> dict:
    prompt = f"""
    DEMANDE CLIENT : {user_input}
    CONTRAINTES ATTENDUES : {expected['must_respect']}
    BUDGET MAX : {expected['max_budget']}
    
    RÉPONSE AGENT : {agent_output}
    """
    
    response = litellm.completion(
        model=MODEL,
        messages=[
            {"role": "system", "content": MULTIAGENT_JUDGE_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0
    )
    
    content = response.choices[0].message.content.strip()
    try:
        start_index = content.find('{')
        end_index = content.rfind('}')
        if start_index != -1 and end_index != -1:
            json_str = content[start_index : end_index + 1]
            return json.loads(json_str)
        else:
            return {"error": "No JSON found", "raw": content}
    except json.JSONDecodeError:
        return {"error": "Invalid JSON", "raw": content}


if __name__ == "_main_":
    # Partie 1.1 / 1.2
    # answer = ask_chef("Que me proposes-tu pour un dîner léger d'hiver ?")
    # print(answer)

    # Partie 1.3
    # question = "Que me proposes-tu pour un dîner léger d'hiver ?"
    # for temp in [0.1, 0.7, 1.2]:
    #     print(f"\nTemperature: {temp}")
    #     answer = ask_chef(question, temperature=temp)
    #     print(answer)

    # Partie 2
    # result = plan_weekly_menu("Repas pour famille de 6, budget illimité, deux membre vegan")
    # print(result.get("menu", f"Erreur : {result.get('error')}"))

    # Partie 3.1 — créer le dataset (à lancer UNE SEULE FOIS)
    # create_eval_dataset()

    # Partie 3.4 — lancer l'expérience
    # run_chefbot_experiment()

    # Partie 4.1 — Test des outils
    # print("\n Partie 4.1 ")
    # print(check_fridge())
    # print(get_recipe("quiche"))
    # print(check_dietary_info("lait"))

    # Partie 4.2 — Boucle agent
    # print("\n Partie 4.2 ")
    # question = "Que puis-je cuisiner avec ce qu'il y a dans mon frigo ? Vérifie les allergies aussi."
    # response = agent_loop(question)
    # print(f"\nRéponse finale : {response}")

    # Partie 4.3 — smolagents
    # run_smolagents_demo()

    # Partie 5.1 — Test MenuDatabaseTool
    # print("\n Partie 5.1 ")
    # menu_tool = MenuDatabaseTool()
    # print("Recherche 'plat' sans lactose :")
    # print(menu_tool.forward(category="plat", without_allergen="lactose"))

    # Partie 5.2 — Serveur Intelligent
    # run_restaurant_agent()

    # Partie 5.3 — Agent Conversationnel
    # run_restaurant_chat()

    # Partie 6.1 — Multi-Agent
    # run_multi_agent_system()

    # Partie 7.1 — Dataset
    # create_multiagent_dataset()

    # Partie 7.2 — Test Juge
    print("\n--- Partie 7.2 Test Juge ---")
    mock_input = "Diner 2 personnes budget 30e"
    mock_output = "Je propose une Salade César (12e) et un Poulet Rôti (16e). Total 28e."
    mock_expected = {"must_respect": ["2 personnes"], "max_budget": 30}
    
    score = multiagent_judge(mock_input, mock_output, mock_expected)
    print("Score du juge :", score)

    get_client().flush()