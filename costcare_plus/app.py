# ------------------------------------------
# CMPSC 463: Project 2
# Date: 12/06/2026
# Created by: Henry Nov & Ergi Demiraj
# Purpose: Develop an algorithm-centered system inspired by challenges related to healthcare affordability and access.
# ------------------------------------------

from flask import Flask, render_template, request, redirect, url_for, session, flash
import heapq
import math

app = Flask(__name__)
app.secret_key = "costcare-plus-local-demo"

# ============================================================
# SAMPLE DATA
# ============================================================

PATIENTS = [
    {"id": "P1", "node": "N1", "demand": 30, "insurance": "A", "budget": 100},
    {"id": "P2", "node": "N3", "demand": 25, "insurance": "B", "budget": 120},
    {"id": "P3", "node": "N6", "demand": 20, "insurance": "A", "budget": 90},
    {"id": "P4", "node": "N8", "demand": 15, "insurance": "C", "budget": 150}
]

CLINICS = [
    {"id": "C1", "node": "N2", "capacity": 35,
     "insurance": ["A", "B"], "price": 45},
    {"id": "C2", "node": "N5", "capacity": 30,
     "insurance": ["A", "C"], "price": 55},
    {"id": "C3", "node": "N7", "capacity": 25,
     "insurance": ["B", "C"], "price": 40},
    {"id": "C4", "node": "N9", "capacity": 20,
     "insurance": ["A", "B", "C"], "price": 65}
]

NODES = [f"N{i}" for i in range(1, 11)]

# Edge weights represent road travel time in minutes.
ROAD_EDGES = [
    ("N1", "N2", 4),
    ("N1", "N3", 7),
    ("N2", "N3", 3),
    ("N2", "N4", 6),
    ("N3", "N4", 2),
    ("N3", "N5", 5),
    ("N4", "N5", 3),
    ("N4", "N6", 7),
    ("N5", "N6", 2),
    ("N5", "N7", 6),
    ("N6", "N7", 3),
    ("N6", "N8", 5),
    ("N7", "N8", 2),
    ("N7", "N9", 6),
    ("N8", "N9", 3),
    ("N9", "N10", 4),
    ("N8", "N10", 7)
]

# Modeling assumption: one travel minute is treated as $1.
# Visit price + travel cost must not exceed the patient's budget.
TRAVEL_COST_PER_MINUTE = 1.0

# Penalty used by the greedy location recommendation for unserved demand.
UNSERVED_PENALTY = 10000


# ============================================================
# GRAPH CONSTRUCTION
# ============================================================

def build_graph():
    graph = {node: [] for node in NODES}

    for u, v, weight in ROAD_EDGES:
        graph[u].append((v, weight))
        graph[v].append((u, weight))

    return graph


# ============================================================
# DIJKSTRA'S SHORTEST-PATH ALGORITHM
# ============================================================

def dijkstra(graph, source):
    distances = {node: math.inf for node in graph}
    distances[source] = 0

    priority_queue = [(0, source)]

    while priority_queue:
        current_distance, current_node = heapq.heappop(
            priority_queue
        )

        if current_distance != distances[current_node]:
            continue

        for neighbor, weight in graph[current_node]:
            new_distance = current_distance + weight

            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance

                heapq.heappush(
                    priority_queue,
                    (new_distance, neighbor)
                )

    return distances


def dijkstra_with_path(graph, source, target):
    """
    Calculate the shortest travel time and reconstruct
    the ordered road-node path from source to target.
    """

    distances = {node: math.inf for node in graph}
    previous = {node: None for node in graph}

    distances[source] = 0
    priority_queue = [(0, source)]

    while priority_queue:
        current_distance, current_node = heapq.heappop(
            priority_queue
        )

        if current_distance != distances[current_node]:
            continue

        if current_node == target:
            break

        for neighbor, weight in graph[current_node]:
            new_distance = current_distance + weight

            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                previous[neighbor] = current_node

                heapq.heappush(
                    priority_queue,
                    (new_distance, neighbor)
                )

    if distances[target] == math.inf:
        return [], math.inf

    # Reconstruct the route by following previous nodes backward.
    path = []
    current_node = target

    while current_node is not None:
        path.append(current_node)
        current_node = previous[current_node]

    path.reverse()

    return path, distances[target]


# ============================================================
# CALCULATE ALL PATIENT-TO-CLINIC ROUTES
# ============================================================

def calculate_routes(patients, clinics):
    graph = build_graph()
    routes = {}

    for patient in patients:
        distances = dijkstra(graph, patient["node"])

        routes[patient["id"]] = {}

        for clinic in clinics:
            routes[patient["id"]][clinic["id"]] = (
                distances[clinic["node"]]
            )

    return routes


def calculate_route_paths(patients, clinics):
    """
    Calculate the actual shortest road path for every
    patient-group and healthcare-facility combination.
    """

    graph = build_graph()
    route_paths = {}

    for patient in patients:
        route_paths[patient["id"]] = {}

        for clinic in clinics:
            path, travel_time = dijkstra_with_path(
                graph,
                patient["node"],
                clinic["node"]
            )

            route_paths[patient["id"]][clinic["id"]] = {
                "nodes": path,
                "time": travel_time
            }

    return route_paths


# ============================================================
# MINIMUM-COST FLOW
# ============================================================

class FlowEdge:
    def __init__(self, to, reverse, capacity, cost):
        self.to = to
        self.reverse = reverse
        self.capacity = capacity
        self.cost = cost
        self.original_capacity = capacity


def add_flow_edge(network, source, target, capacity, cost):
    forward = FlowEdge(
        target,
        len(network[target]),
        capacity,
        cost
    )

    backward = FlowEdge(
        source,
        len(network[source]),
        0,
        -cost
    )

    network[source].append(forward)
    network[target].append(backward)

    return forward


def minimum_cost_assignment(patients, clinics, routes):
    patient_count = len(patients)
    clinic_count = len(clinics)

    source = 0
    patient_start = 1
    clinic_start = patient_start + patient_count
    sink = clinic_start + clinic_count

    network = [[] for _ in range(sink + 1)]

    assignment_edges = {}

    # Source -> patient groups.
    for i, patient in enumerate(patients):
        add_flow_edge(
            network,
            source,
            patient_start + i,
            patient["demand"],
            0
        )

    # Healthcare facilities -> sink.
    # Each clinic's capacity limits its total assigned patients.
    for j, clinic in enumerate(clinics):
        add_flow_edge(
            network,
            clinic_start + j,
            sink,
            clinic["capacity"],
            0
        )

    # Patient groups -> eligible healthcare facilities.
    for i, patient in enumerate(patients):
        for j, clinic in enumerate(clinics):

            travel_minutes = routes[patient["id"]][clinic["id"]]

            if not math.isfinite(travel_minutes):
                continue

            travel_cost = (
                travel_minutes * TRAVEL_COST_PER_MINUTE
            )

            combined_cost = clinic["price"] + travel_cost

            insurance_accepted = (
                patient["insurance"] in clinic["insurance"]
            )

            within_budget = (
                combined_cost <= patient["budget"]
            )

            if insurance_accepted and within_budget:
                # Convert dollars to integer cents for flow costs.
                unit_cost = int(round(combined_cost * 100))

                edge = add_flow_edge(
                    network,
                    patient_start + i,
                    clinic_start + j,
                    patient["demand"],
                    unit_cost
                )

                assignment_edges[(i, j)] = edge

    # Successive shortest augmenting paths with node potentials.
    node_count = len(network)
    potential = [0] * node_count
    total_flow = 0

    while True:
        distances = [math.inf] * node_count
        previous_node = [-1] * node_count
        previous_edge = [-1] * node_count

        distances[source] = 0
        priority_queue = [(0, source)]

        while priority_queue:
            current_distance, current_node = heapq.heappop(
                priority_queue
            )

            if current_distance != distances[current_node]:
                continue

            for edge_index, edge in enumerate(network[current_node]):
                if edge.capacity <= 0:
                    continue

                reduced_cost = (
                    edge.cost
                    + potential[current_node]
                    - potential[edge.to]
                )

                new_distance = current_distance + reduced_cost

                if new_distance < distances[edge.to]:
                    distances[edge.to] = new_distance
                    previous_node[edge.to] = current_node
                    previous_edge[edge.to] = edge_index

                    heapq.heappush(
                        priority_queue,
                        (new_distance, edge.to)
                    )

        if distances[sink] == math.inf:
            break

        for node in range(node_count):
            if distances[node] < math.inf:
                potential[node] += distances[node]

        # Find the maximum flow that can pass through this path.
        amount = 10**9
        node = sink

        while node != source:
            parent = previous_node[node]

            if parent == -1:
                amount = 0
                break

            edge = network[parent][previous_edge[node]]
            amount = min(amount, edge.capacity)
            node = parent

        if amount == 0:
            break

        # Update forward and reverse residual capacities.
        node = sink

        while node != source:
            parent = previous_node[node]
            edge = network[parent][previous_edge[node]]

            edge.capacity -= amount
            network[node][edge.reverse].capacity += amount

            node = parent

        total_flow += amount

    # Extract the final assignments from the flow edges.
    assignments = []

    clinic_load = {
        clinic["id"]: 0 for clinic in clinics
    }

    patient_assigned = {
        patient["id"]: 0 for patient in patients
    }

    for (i, j), edge in assignment_edges.items():
        assigned_people = (
            edge.original_capacity - edge.capacity
        )

        if assigned_people <= 0:
            continue

        patient = patients[i]
        clinic = clinics[j]

        minutes = routes[patient["id"]][clinic["id"]]

        travel_cost = minutes * TRAVEL_COST_PER_MINUTE
        combined_cost = clinic["price"] + travel_cost

        assignments.append({
            "patient": patient["id"],
            "clinic": clinic["id"],
            "people": assigned_people,
            "minutes": minutes,
            "price": clinic["price"],
            "travel_cost": travel_cost,
            "unit_cost": combined_cost,
            "total_cost": assigned_people * combined_cost
        })

        patient_assigned[patient["id"]] += assigned_people
        clinic_load[clinic["id"]] += assigned_people

    # Calculate any demand that could not be assigned.
    unserved_groups = []

    for patient in patients:
        remaining = (
            patient["demand"]
            - patient_assigned[patient["id"]]
        )

        if remaining > 0:
            unserved_groups.append({
                "patient": patient["id"],
                "people": remaining
            })

    total_cost = sum(
        item["total_cost"] for item in assignments
    )

    return {
        "assignments": assignments,
        "clinic_load": clinic_load,
        "patient_assigned": patient_assigned,
        "assigned": total_flow,
        "unserved_groups": unserved_groups,
        "unserved": sum(
            item["people"] for item in unserved_groups
        ),
        "total_cost": total_cost
    }


# ============================================================
# GREEDY FACILITY-LOCATION RECOMMENDATION
# ============================================================

def recommend_clinic_location(patients, clinics):
    current_routes = calculate_routes(patients, clinics)

    current_result = minimum_cost_assignment(
        patients,
        clinics,
        current_routes
    )

    occupied_nodes = {
        clinic["node"] for clinic in clinics
    }

    candidates = []

    for node in NODES:
        if node in occupied_nodes:
            continue

        new_clinic = {
            "id": "NEW",
            "node": node,
            "capacity": 25,
            "insurance": ["A", "B", "C"],
            "price": 35
        }

        trial_clinics = clinics + [new_clinic]

        trial_routes = calculate_routes(
            patients,
            trial_clinics
        )

        trial_result = minimum_cost_assignment(
            patients,
            trial_clinics,
            trial_routes
        )

        score = (
            trial_result["total_cost"]
            + trial_result["unserved"] * UNSERVED_PENALTY
        )

        candidates.append({
            "node": node,
            "cost": trial_result["total_cost"],
            "unserved": trial_result["unserved"],
            "score": score,
            "served": trial_result["assigned"],
            "current_cost": current_result["total_cost"],
            "current_unserved": current_result["unserved"]
        })

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda item: (item["score"], item["cost"])
    )


# ============================================================
# SCENARIO SETTINGS
# ============================================================

def get_current_data():
    patients = [
        dict(patient) for patient in PATIENTS
    ]

    clinics = [
        dict(
            clinic,
            insurance=list(clinic["insurance"])
        )
        for clinic in CLINICS
    ]

    closed_clinic = session.get("closed_clinic", "")
    capacity_boost = int(session.get("capacity_boost", 0))
    price_change = int(session.get("price_change", 0))

    if closed_clinic:
        clinics = [
            clinic for clinic in clinics
            if clinic["id"] != closed_clinic
        ]

    for clinic in clinics:
        clinic["capacity"] += capacity_boost
        clinic["price"] = max(
            0,
            clinic["price"] + price_change
        )

    return patients, clinics


# ============================================================
# MAIN FLASK ROUTE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":
        action = request.form.get("action")

        if action == "close":
            session["closed_clinic"] = request.form.get(
                "clinic", ""
            )

            flash("Clinic closing scenario applied.")

        elif action == "capacity":
            session["capacity_boost"] = int(
                request.form.get("capacity_boost", 0)
            )

            flash("Clinic capacity scenario applied.")

        elif action == "prices":
            session["price_change"] = int(
                request.form.get("price_change", 0)
            )

            flash("Clinic price scenario applied.")

        elif action == "recommend":
            patients, clinics = get_current_data()

            recommendation = recommend_clinic_location(
                patients,
                clinics
            )

            if recommendation:
                session["recommended_node"] = (
                    recommendation["node"]
                )

                flash(
                    "Recommended new clinic location: "
                    + recommendation["node"]
                )

        elif action == "reset":
            for key in (
                "closed_clinic",
                "capacity_boost",
                "price_change",
                "recommended_node"
            ):
                session.pop(key, None)

            flash("Original sample scenario restored.")

        return redirect(url_for("index"))

    patients, clinics = get_current_data()

    # Calculate shortest travel times.
    routes = calculate_routes(patients, clinics)

    # Calculate the actual road-node sequence for every route.
    route_paths = calculate_route_paths(patients, clinics)

    # Solve the regional patient-to-clinic assignment.
    result = minimum_cost_assignment(
        patients,
        clinics,
        routes
    )

    # Calculate a greedy recommendation for a new clinic.
    recommendation = recommend_clinic_location(
        patients,
        clinics
    )

    return render_template(
        "index.html",
        patients=patients,
        clinics=clinics,
        all_clinics=CLINICS,
        result=result,
        routes=routes,
        route_paths=route_paths,
        recommendation=recommendation,
        nodes=NODES,
        road_edges=ROAD_EDGES,
        total_demand=sum(
            patient["demand"] for patient in patients
        ),
        closed_clinic=session.get("closed_clinic", ""),
        capacity_boost=session.get("capacity_boost", 0),
        price_change=session.get("price_change", 0),
        recommended_node=session.get("recommended_node", "")
    )


if __name__ == "__main__":
    app.run(debug=True)