# ---
# jupyter:
#   jupytext:
#     formats: ipynb,vet-clinic//py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Hydra RDF LPG
#     language: python
#     name: hydra-rdf-lpg
# ---

# %% [markdown]
# # Vet Clinic: CSV → Property Graph → RDF
#
# This notebook demonstrates using Hydra to convert relational CSV data into a **property graph** and then into **RDF/SHACL**.
#
# ## Domain model
#
# | Source file | Graph role |
# |---|---|
# | `owners.csv` | **Owner** vertices |
# | `pets.csv` | **Pet** vertices |
# | `appointments.csv` | **Appointment** vertices |
# | `pets.csv` | **owns** edges (Owner → Pet) |
# | `appointments.csv` | **hasAppt** edges (Owner → Appointment) |
# | `appointments.csv` | **involvesPet** edges (Appointment → Pet) |
# | `pet_friendships.csv` | **friendsWith** edges (Pet → Pet) |
# | `pet_fights.csv` | **foughtWith** edges (Pet → Pet) |

# %% [markdown]
# ## Step 0 — Setup pixi environment
#
# Run the following from the HydraPop project root to install dependencies and register the Jupyter kernel:
#
# `pixi install`
#
# `pixi run register-kernel`
#
# Re-open this notebook, select the `Hydra RDF LPG` kernel (Kernel > Change Kernel > HydraPop).

# %% [markdown]
# ## Step 1 — Embed the CSV data
#
# The five CSV files are embedded directly so the notebook is self-contained.  
# They are written to a temporary directory that is reused throughout the notebook.

# %%
from pathlib import Path

# ── File paths configuration ───────────────────────────────────────────────────
# Set your input CSV file paths here
DATA_DIR          = "data"
OWNERS_PATH       = Path(f"{DATA_DIR}/owners.csv")
PETS_PATH         = Path(f"{DATA_DIR}/pets.csv")
APPOINTMENTS_PATH = Path(f"{DATA_DIR}/appointments.csv")
FRIENDSHIPS_PATH  = Path(f"{DATA_DIR}/pet_friendships.csv")
FIGHTS_PATH       = Path(f"{DATA_DIR}/pet_fights.csv")

# ── Output directory ───────────────────────────────────────────────────────────
TMP_DIR = Path("./pet-temp")
TMP_DIR.mkdir(parents=True, exist_ok=True)  # Create directory if it doesn't exist

# ── Copy files to output directory ────────────────────────────────────────────
import shutil

csv_files = {
    "owners.csv":          OWNERS_PATH,
    "pets.csv":            PETS_PATH,
    "appointments.csv":    APPOINTMENTS_PATH,
    "pet_friendships.csv": FRIENDSHIPS_PATH,
    "pet_fights.csv":      FIGHTS_PATH,
}

for name, src_path in csv_files.items():
    if not src_path.exists():
        print(f"File not found, skipping: {src_path}")
        continue
    shutil.copy2(src_path, TMP_DIR / name)

print(f"CSV files written to: {TMP_DIR}")
for f in sorted(TMP_DIR.iterdir()):
    lines = f.read_text().splitlines()
    print(f"  {f.name}: {len(lines)-1} data rows")

# %% [markdown]
# ## Step 2 — Imports

# %%
from typing import cast
from hydra.dsl.python import FrozenDict, Just, Nothing, Left, Right
import hydra.core as core
import hydra.pg.model as pg
import hydra.tabular as tabular
import hydra.relational as relational
import hydra.rewriting as rewriting
import hydra.rdf.syntax as rdf
import hydra.rdf.utils as rdf_utils
import hydra.rdf.serde as rdf_serde
import hydra.shacl.model as shacl
import hydra.pg.rdf.environment as pg_rdf_env
import hydra.pg.rdf.mappings as pg_rdf_mappings
import hydra.shacl.coder as shacl_coder
import hydra.demos.genpg.transform as Transform
import hydra.dsl.types as types
from hydra.context import Context
from hydra.lexical import graph_with_primitives
from hydra.sources.libraries import standard_library

print("Imports OK.")     

# %% [markdown]
# ## Step 3 — DSL helpers
#
# These small Python functions mirror the Haskell `column`, `vertex`, `edge`, and `property` helpers
# from `Hydra.Ext.Dsl.Pg.Mappings`.  They let us write readable mapping specifications
# instead of raw `hydra.core` term constructors.
#
# **How it works:**
# - `col(col_name)` creates a row-accessor term using a placeholder table name `(((temp)))`.
# - `vertex_spec` / `edge_spec` call `_replace_table` to substitute the real CSV filename
#   everywhere the placeholder appears.  The Transform engine uses those embedded filenames
#   to discover which CSV file each spec belongs to.

# %%
_TEMP = "(((temp)))"

# ── Low-level term constructors ───────────────────────────────────────────────

def _app(f: core.Term, x: core.Term) -> core.Term:
    return core.TermApplication(core.Application(f, x))

def _lam(param: str, body: core.Term) -> core.Term:
    return core.TermLambda(core.Lambda(core.Name(param), Nothing(), body))

def _prim(name: str) -> core.Term:
    return core.TermVariable(core.Name(name))

def _var(name: str) -> core.Term:
    return core.TermVariable(core.Name(name))

def _str(s: str) -> core.Term:
    return core.TermLiteral(core.LiteralString(s))


# ── Column accessor: r -> Maybe v ─────────────────────────────────────────────

def col(col_name: str) -> core.Term:
    """Return a term that, when applied to a CSV row record, extracts the named column value (as Maybe)."""
    return core.TermProject(core.Projection(core.Name(_TEMP), core.Name(col_name)))


# ── ID builders ──────────────────────────────────────────────────────────────

def _decapitalize(s: str) -> str:
    return s[0].lower() + s[1:] if s else s

def labeled_int_id(label: str, col_name: str) -> core.Term:
    """
    Create an id function:  r -> Maybe String
    that converts an integer column to a string like "owner_3".
    """
    prefix = _decapitalize(label)
    col_term = col(col_name)
    # lambda r -> maybes.map (lambda i -> strings.cat [prefix, "_", showInt32 i]) (col r)
    return _lam("r",
        _app(
            _app(_prim("hydra.lib.maybes.map"),
                 _lam("i",
                      _app(_prim("hydra.lib.strings.cat"),
                           core.TermList((
                               _str(prefix),
                               _str("_"),
                               _app(_prim("hydra.lib.literals.showInt32"), _var("i")),
                           ))))),
            _app(col_term, _var("r"))))

def _constant_unit() -> core.Term:
    """Edge id placeholder: lambda _ -> unit  (used when the edge id is not significant)."""
    return _lam("_", core.TermUnit())


# ── Replace placeholder table name ───────────────────────────────────────────

def _replace_table(table_name: str, term: core.Term) -> core.Term:
    """Substitute the real CSV filename for the placeholder in every projection."""
    def f(recurse, t):
        match t:
            case core.TermProject(value=core.Projection(type_name=tn, field=fn)):
                if tn.value == _TEMP:
                    return core.TermProject(core.Projection(core.Name(table_name), fn))
                return recurse(t)
            case _:
                return recurse(t)
    return rewriting.rewrite_term(f, term)


# ── Vertex / edge spec constructors ──────────────────────────────────────────

def vertex_spec(table: str, label: str, id_term: core.Term,
                props: list[tuple[str, core.Term]]) -> pg.Vertex:
    """Create a Vertex[Term] mapping specification."""
    return pg.Vertex(
        pg.VertexLabel(label),
        _replace_table(table, id_term),
        FrozenDict({pg.PropertyKey(k): _replace_table(table, v) for k, v in props}),
    )

def edge_spec(table: str, label: str,
              out_term: core.Term, in_term: core.Term,
              props: list[tuple[str, core.Term]] = ()) -> pg.Edge:
    """Create an Edge[Term] mapping specification (id is always unit)."""
    return pg.Edge(
        pg.EdgeLabel(label),
        _replace_table(table, _constant_unit()),
        _replace_table(table, out_term),
        _replace_table(table, in_term),
        FrozenDict({pg.PropertyKey(k): _replace_table(table, v) for k, v in props}),
    )

print("DSL helpers defined.")


# %% [markdown]
# ## Step 4 — Database schema
#
# A **database schema** declares the CSV column names and their types.  
# It is used to parse each cell into a typed Hydra term.

# %%
def _tbl(name, *cols):
    return tabular.TableType(
        relational.RelationName(name),
        tuple(cols))

def _col(name, typ):
    return tabular.ColumnType(relational.ColumnName(name), typ)

# Convenient type aliases
INT32  = types.int32()
STRING = types.string()


# ── Table types ───────────────────────────────────────────────────────────────

owners_table = _tbl("owners.csv",
    _col("owner_id",   INT32),
    _col("owner_name", STRING),
    _col("email",      STRING),
    _col("afraid_of",  STRING),
)

pets_table = _tbl("pets.csv",
    _col("pet_id",      INT32),
    _col("name",        STRING),
    _col("animal_type", STRING),
    _col("owner",       STRING),
    _col("owner_id",    INT32),
)

appointments_table = _tbl("appointments.csv",
    _col("appt_id",               INT32),
    _col("owner_id",              INT32),
    _col("owner_name",            STRING),
    _col("pet_id",                INT32),
    _col("pet_name",              STRING),
    _col("day",                   STRING),
    _col("time",                  STRING),
    _col("reason_for_appointment",STRING),
)

pet_friendships_table = _tbl("pet_friendships.csv",
    _col("friendship_id",   INT32),
    _col("pet1_id",         INT32),
    _col("pet1_name",       STRING),
    _col("pet2_id",         INT32),
    _col("pet2_name",       STRING),
    _col("bonding_activity",STRING),
)

pet_fights_table = _tbl("pet_fights.csv",
    _col("fight_id",         INT32),
    _col("pet_id_1",         INT32),
    _col("pet_name_1",       STRING),
    _col("pet_id_2",         INT32),
    _col("pet_name_2",       STRING),
    _col("date",             STRING),
    _col("time",             STRING),
    _col("reason_for_fight", STRING),
    _col("winner",           STRING),
)

vet_database_schema = [
    owners_table,
    pets_table,
    appointments_table,
    pet_friendships_table,
    pet_fights_table,
]

print("Database schema defined.")
for t in vet_database_schema:
    print(f"  {t.name.value}: {len(t.columns)} columns")


# %% [markdown]
# ## Step 5 — Mapping
#
# A **mapping** is a `LazyGraph[Term]`: a list of vertex specs and edge specs where
# the id, out-vertex, in-vertex, and property values are *functions* over CSV rows.  
# The Transform engine applies each spec to every row in the corresponding CSV file.

# %%
def vet_mapping() -> pg.LazyGraph:
    return pg.LazyGraph(
        # ── Vertices ─────────────────────────────────────────────────────────
        vertices=(
            vertex_spec("owners.csv", "Owner",
                id_term=labeled_int_id("Owner", "owner_id"),
                props=[
                    ("name",     col("owner_name")),
                    ("email",    col("email")),
                    ("afraidOf", col("afraid_of")),
                ]),

            vertex_spec("pets.csv", "Pet",
                id_term=labeled_int_id("Pet", "pet_id"),
                props=[
                    ("name",       col("name")),
                    ("animalType", col("animal_type")),
                ]),

            vertex_spec("appointments.csv", "Appointment",
                id_term=labeled_int_id("Appointment", "appt_id"),
                props=[
                    ("day",                  col("day")),
                    ("time",                 col("time")),
                    ("reasonForAppointment", col("reason_for_appointment")),
                ]),
        ),

        # ── Edges ─────────────────────────────────────────────────────────────
        edges=(
            # owns: Owner → Pet  (from pets.csv)
            edge_spec("pets.csv", "owns",
                out_term=labeled_int_id("Owner", "owner_id"),
                in_term=labeled_int_id("Pet", "pet_id")),

            # hasAppt: Owner → Appointment  (from appointments.csv)
            edge_spec("appointments.csv", "hasAppt",
                out_term=labeled_int_id("Owner", "owner_id"),
                in_term=labeled_int_id("Appointment", "appt_id")),

            # involvesPet: Appointment → Pet  (from appointments.csv)
            edge_spec("appointments.csv", "involvesPet",
                out_term=labeled_int_id("Appointment", "appt_id"),
                in_term=labeled_int_id("Pet", "pet_id")),

            # friendsWith: Pet → Pet  (from pet_friendships.csv)
            edge_spec("pet_friendships.csv", "friendsWith",
                out_term=labeled_int_id("Pet", "pet1_id"),
                in_term=labeled_int_id("Pet", "pet2_id"),
                props=[
                    ("bondingActivity", col("bonding_activity")),
                ]),

            # foughtWith: Pet → Pet  (from pet_fights.csv)
            edge_spec("pet_fights.csv", "foughtWith",
                out_term=labeled_int_id("Pet", "pet_id_1"),
                in_term=labeled_int_id("Pet", "pet_id_2"),
                props=[
                    ("date",           col("date")),
                    ("time",           col("time")),
                    ("reasonForFight", col("reason_for_fight")),
                    ("winner",         col("winner")),
                ]),
        ),
    )

print("Mapping defined.")
m = vet_mapping()
print(f"  Vertex specs: {len(m.vertices)}")
print(f"  Edge specs:   {len(m.edges)}")

# %% [markdown]
# ## Step 6 — Run the CSV → Property Graph pipeline

# %%
import os

def decode_table_io(table_type, path):
    with open(path) as f:
        raw_lines = tuple(f.read().splitlines())
    result = Transform.parse_table_lines(True, raw_lines)
    match result:
        case Left(value=err):  raise ValueError(f"CSV parse error in {path}: {err}")
        case Right(value=tbl): pass
    result = Transform.decode_table(table_type, tbl)
    match result:
        case Left(value=err):      raise ValueError(f"Decode error in {path}: {err}")
        case Right(value=decoded): return decoded


def run_pipeline(source_dir, table_schemas, mapping):
    g  = graph_with_primitives(tuple(standard_library().values()), ())
    cx = Context(trace=(), messages=(), other=FrozenDict({}))

    # Group specs by source table
    specs_result = Transform.element_specs_by_table(mapping)
    match specs_result:
        case Left(value=err):        raise ValueError(f"Mapping error: {err}")
        case Right(value=by_table):  pass

    tbl_by_name = Transform.table_types_by_name(tuple(table_schemas))

    all_vertices, all_edges = [], []
    for tname, (vspecs, especs) in by_table.items():
        ttype = tbl_by_name.get(relational.RelationName(tname))
        if ttype is None:
            raise ValueError(f"Unknown table: {tname}")
        path   = os.path.join(source_dir, tname)
        table  = decode_table_io(ttype, path)
        result = Transform.transform_table_rows(cx, g, vspecs, especs, ttype, table.data)
        match result:
            case Left(value=err):        raise ValueError(f"Transform error: {err}")
            case Right(value=(vs, es)):  pass
        all_vertices.extend(vs)
        all_edges.extend(es)

    return Transform.make_lazy_graph(tuple(all_vertices), tuple(all_edges))


# Run
lazy_graph = run_pipeline(str(TMP_DIR), vet_database_schema, vet_mapping())

print(f"Property graph built:")
print(f"  Vertices: {len(lazy_graph.vertices)}")
print(f"  Edges:    {len(lazy_graph.edges)}")


# %% [markdown]
# ## Step 7 — Inspect the property graph

# %%
def term_to_str(term):
    """Human-readable representation of a Hydra literal term."""
    match term:
        case core.TermLiteral(value=core.LiteralString(value=s)):   return s
        case core.TermLiteral(value=core.LiteralInteger(
                value=core.IntegerValueInt32(value=i))):             return str(i)
        case core.TermUnit():                                        return "()"
        case _:                                                      return repr(term)

# ── Vertices ──────────────────────────────────────────────────────────────────
print("=== Vertices ===")
by_label = {}
for v in lazy_graph.vertices:
    by_label.setdefault(v.label.value, []).append(v)

for label in sorted(by_label):
    print(f"\n[{label}] ({len(by_label[label])} nodes)")
    for v in by_label[label][:5]:
        props = {k.value: term_to_str(val) for k, val in v.properties.items()}
        print(f"  id={term_to_str(v.id)}  {props}")
    if len(by_label[label]) > 5:
        print(f"  ... ({len(by_label[label]) - 5} more)")

# ── Edges ─────────────────────────────────────────────────────────────────────
print("\n=== Edges ===")
by_edge_label = {}
for e in lazy_graph.edges:
    by_edge_label.setdefault(e.label.value, []).append(e)

for label in sorted(by_edge_label):
    print(f"\n[{label}] ({len(by_edge_label[label])} edges)")
    for e in by_edge_label[label][:5]:
        props = {k.value: term_to_str(val) for k, val in e.properties.items()}
        line  = f"  {term_to_str(e.out)} → {term_to_str(e.in_)}"
        if props:
            line += f"  {props}"
        print(line)
    if len(by_edge_label[label]) > 5:
        print(f"  ... ({len(by_edge_label[label]) - 5} more)")

# %%
from hydra.pg.graphson.utils import pg_elements_to_graphson, encode_term_value
import hydra.json.writer as json_writer
import json as _json

# Convert lazy graph elements to GraphSON format
elements = []
for v in lazy_graph.vertices:
    elements.append(pg.ElementVertex(v))
for e in lazy_graph.edges:
    elements.append(pg.ElementEdge(e))

print(f"Created {len(elements)} elements ({len(lazy_graph.vertices)} vertices, {len(lazy_graph.edges)} edges)")

print("Converting to GraphSON...")
graphson_result = pg_elements_to_graphson(encode_term_value, tuple(elements))
match graphson_result:
    case Left(value=err):
        print(f"ERROR in graphson conversion: {err}")
        raise ValueError(f"GraphSON encoding error: {err}")
    case Right(value=json_values):
        print(f"GraphSON conversion successful: {len(json_values)} JSON values")

json_strings = [json_writer.print_json(jv) for jv in json_values]
print(f"Serialized to {len(json_strings)} JSON strings")
# one line for each record
graphson_lines = []
for raw in json_strings:
    vertex = _json.loads(raw)
    graphson_lines.append(_json.dumps(vertex, separators=(',', ':')))

# Write to file
out_lazygraph = TMP_DIR / "vet-lazygraph.json"
with open(out_lazygraph, 'w') as f:
    f.write("\n".join(graphson_lines))
    if json_strings:
        f.write("\n")

print(f"Wrote {len(json_strings)} JSON elements to {out_lazygraph}")
if json_strings:
    print("\n--- First JSON element ---")
    print(json_strings[0])

# %% [markdown]
# ## Step 8 — Convert the property graph to RDF (N-Triples)
#
# Each vertex becomes an RDF resource typed with its label.  
# Each edge becomes an RDF triple `out --label--> in`.  
# Properties become datatype-literal triples.

# %%
DEMO_NS = "urn:hydra:vet:"

def _term_to_iri(prefix, term):
    match term:
        case core.TermLiteral(value=core.LiteralString(value=s)):
            return rdf.Iri(DEMO_NS + prefix + s)
        case core.TermLiteral(value=core.LiteralInteger(
                value=core.IntegerValueInt32(value=i))):
            return rdf.Iri(DEMO_NS + prefix + str(i))
        case _:
            return rdf.Iri(DEMO_NS + prefix + "?")

def _term_to_literal(term):
    match term:
        case core.TermLiteral(value=lit):
            return rdf_utils.encode_literal(lit)
        case _:
            xsd = "http://www.w3.org/2001/XMLSchema#"
            return rdf.Literal(str(term), rdf.Iri(xsd + "string"), Nothing())

rdf_env = pg_rdf_env.PgRdfEnvironment(
    encode_vertex_id     = lambda v:  _term_to_iri("vertex:", v),
    encode_vertex_label  = lambda vl: rdf.Iri(DEMO_NS + vl.value),
    encode_edge_id       = lambda v:  _term_to_iri("edge:",   v),
    encode_edge_label    = lambda el: rdf.Iri(DEMO_NS + el.value),
    encode_property_key  = lambda pk: rdf.Iri(DEMO_NS + pk.value),
    encode_property_value= _term_to_literal,
)

# Encode vertices and edges as RDF descriptions
vertex_descs = [pg_rdf_mappings.encode_vertex(rdf_env, v) for v in lazy_graph.vertices]
edge_descs   = [pg_rdf_mappings.encode_edge(rdf_env,   e) for e in lazy_graph.edges]
data_graph   = rdf_utils.descriptions_to_graph(tuple(vertex_descs + edge_descs))

print(f"RDF data graph: {len(list(data_graph.value))} triples")


# %%
# ── N-Triples serialisation via hydra.rdf.serde ───────────────────────────────

def graph_to_ntriples(g):
    """Serialize a Hydra RDF graph to a sorted N-Triples string."""
    return "\n".join(sorted(rdf_serde.rdf_graph_to_ntriples(g).splitlines()))

data_nt = graph_to_ntriples(data_graph)

# Save to file and preview
out_data = TMP_DIR / "vet-data.nt"
out_data.write_text(data_nt)
print(f"Wrote {len(data_nt.splitlines())} N-Triple lines to {out_data}")
print()
print("--- First 20 triples ---")
for line in data_nt.splitlines()[:20]:
    print(line)


# %% [markdown]
# ## Step 9 — Graph schema
#
# A **graph schema** declares the vertex and edge *types*: their labels, id types, and property types.  
# It is used later to generate SHACL shapes.

# %%
def _vtype(label, *props):
    return pg.VertexType(pg.VertexLabel(label), INT32, tuple(props))

def _etype(label, out_label, in_label, *props):
    return pg.EdgeType(
        pg.EdgeLabel(label),
        cast(core.Type, core.TypeUnit()),
        pg.VertexLabel(out_label),
        pg.VertexLabel(in_label),
        tuple(props),
    )

def _req(key, typ):
    return pg.PropertyType(pg.PropertyKey(key), typ, True)

def _opt(key, typ):
    return pg.PropertyType(pg.PropertyKey(key), typ, False)


# ── Vertex types ──────────────────────────────────────────────────────────────

_owner_vtype = _vtype("Owner",
    _req("name",     STRING),
    _opt("email",    STRING),
    _opt("afraidOf", STRING),
)

_pet_vtype = _vtype("Pet",
    _req("name",       STRING),
    _opt("animalType", STRING),
)

_appt_vtype = _vtype("Appointment",
    _opt("day",                   STRING),
    _opt("time",                  STRING),
    _opt("reasonForAppointment",  STRING),
)

# ── Edge types ────────────────────────────────────────────────────────────────

_owns_etype         = _etype("owns",        "Owner",       "Pet")
_has_appt_etype     = _etype("hasAppt",     "Owner",       "Appointment")
_involves_pet_etype = _etype("involvesPet", "Appointment", "Pet")
_friends_etype      = _etype("friendsWith", "Pet",         "Pet",
    _opt("bondingActivity", STRING))
_fought_etype       = _etype("foughtWith",  "Pet",         "Pet",
    _opt("date",            STRING),
    _opt("time",            STRING),
    _opt("reasonForFight",  STRING),
    _opt("winner",          STRING),
)


def vet_graph_schema():
    vertices = {
        vt.label: vt
        for vt in [_owner_vtype, _pet_vtype, _appt_vtype]
    }
    edges = {
        et.label: et
        for et in [_owns_etype, _has_appt_etype, _involves_pet_etype,
                   _friends_etype, _fought_etype]
    }
    return pg.GraphSchema(FrozenDict(vertices), FrozenDict(edges))


print("Graph schema defined.")
gs = vet_graph_schema()
print(f"  Vertex types: {[vl.value for vl in gs.vertices]}")
print(f"  Edge types:   {[el.value for el in gs.edges]}")

# %% [markdown]
# ## Step 10 — Generate SHACL shapes from the graph schema
#
# A SHACL **shapes graph** is generated from the *graph schema* (not the data).  
# It can be used to validate RDF data with any SHACL validator.

# %%
# ── Type → XSD IRI helpers ────────────────────────────────────────────────────

XSD = "http://www.w3.org/2001/XMLSchema#"
SH  = "http://www.w3.org/ns/shacl#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"

def _empty_common(constraints=frozenset(), target_class=frozenset()):
    return shacl.CommonProperties(
        constraints=constraints,
        deactivated=None,
        message=rdf.LangStrings(FrozenDict({})),
        severity=shacl.Severity.VIOLATION,
        target_class=target_class,
        target_node=frozenset(),
        target_objects_of=frozenset(),
        target_subjects_of=frozenset())

def _prop_type_to_shape(pt):
    prop_constraints = (
        frozenset([shacl.PropertyShapeConstraintMinCount(1)]) if pt.required else frozenset())
    match pt.value:
        case core.TypeLiteral(value=lt): common = shacl_coder.encode_literal_type(lt)
        case _: common = shacl_coder.encode_literal_type(core.LiteralTypeString())
    return shacl.PropertyShape(
        common=common,
        constraints=prop_constraints,
        default_value=None,
        description=rdf.LangStrings(FrozenDict({})),
        name=rdf.LangStrings(FrozenDict({})),
        order=None,
        path=rdf.Iri(DEMO_NS + pt.key.value))

def _vertex_type_to_node_shape(vt, all_edge_types):
    vlabel = vt.label
    prop_constraints = set()

    # Property shapes
    for pt in vt.properties:
        ps = _prop_type_to_shape(pt)
        prop_constraints.add(shacl.CommonConstraintProperty(
            frozenset([shacl.ReferenceDefinition(
                shacl.Definition(rdf.Iri(DEMO_NS + vlabel.value + "#" + pt.key.value), ps))])))

    # Outgoing edge shapes
    for et in all_edge_types:
        if et.out == vlabel:
            ps = shacl.PropertyShape(
                common=shacl_coder.common([
                    shacl.CommonConstraintClass(frozenset([rdf.RdfsClass(None)])),
                    shacl.CommonConstraintNode(
                        frozenset([shacl.ReferenceNamed(rdf.Iri(DEMO_NS + et.in_.value))]))]),
                constraints=frozenset(),
                default_value=None,
                description=rdf.LangStrings(FrozenDict({})),
                name=rdf.LangStrings(FrozenDict({})),
                order=None,
                path=rdf.Iri(DEMO_NS + et.label.value))
            prop_constraints.add(shacl.CommonConstraintProperty(
                frozenset([shacl.ReferenceDefinition(
                    shacl.Definition(
                        rdf.Iri(DEMO_NS + vlabel.value + "#" + et.label.value), ps))])))

    common = _empty_common(
        constraints=frozenset(prop_constraints),
        target_class=frozenset([rdf.RdfsClass(None)]))
    return shacl.Definition(
        rdf.Iri(DEMO_NS + vlabel.value),
        shacl.ShapeNode(shacl.NodeShape(common)))

def graph_schema_to_shapes(schema):
    all_edge_types = list(schema.edges.values())
    defs = set()
    for vt in schema.vertices.values():
        defs.add(_vertex_type_to_node_shape(vt, all_edge_types))
    return shacl.ShapesGraph(frozenset(defs))

shapes = graph_schema_to_shapes(vet_graph_schema())
print(f"SHACL shapes graph: {len(shapes.value)} node shapes")


# %%
# ── Serialise SHACL shapes to N-Triples ───────────────────────────────────────

def _property_shape_to_triples(subj, ps):
    triples = [
        rdf.Triple(subj, rdf.Iri(RDF_TYPE),  rdf.NodeIri(rdf.Iri(SH + "PropertyShape"))),
        rdf.Triple(subj, rdf.Iri(SH + "path"), rdf.NodeIri(ps.path)),
    ]
    for cc in ps.common.constraints:
        triples += _common_constraint_to_triples(subj, cc)
    for psc in ps.constraints:
        match psc:
            case shacl.PropertyShapeConstraintMinCount(value=n):
                triples.append(rdf.Triple(subj, rdf.Iri(SH + "minCount"),
                    rdf.NodeLiteral(rdf.Literal(str(n), rdf.Iri(XSD + "integer"), Nothing()))))
    return triples

def _common_constraint_to_triples(subj, cc):
    match cc:
        case shacl.CommonConstraintDatatype(value=iri):
            return [rdf.Triple(subj, rdf.Iri(SH + "datatype"), rdf.NodeIri(iri))]
        case shacl.CommonConstraintNode(value=refs):
            return [rdf.Triple(subj, rdf.Iri(SH + "node"),
                               rdf.NodeIri(r.value))
                    for r in refs if isinstance(r, shacl.ReferenceNamed)]
        case shacl.CommonConstraintProperty(value=refs):
            out = []
            for ref in refs:
                match ref:
                    case shacl.ReferenceDefinition(value=defn):
                        out.append(rdf.Triple(subj, rdf.Iri(SH + "property"),
                                              rdf.NodeIri(defn.iri)))
                        out += _property_shape_to_triples(
                            rdf.ResourceIri(defn.iri), defn.target)
                    case shacl.ReferenceNamed(value=iri):
                        out.append(rdf.Triple(subj, rdf.Iri(SH + "property"),
                                              rdf.NodeIri(iri)))
            return out
        case _:
            return []

def _definition_to_triples(defn):
    match defn.target:
        case shacl.ShapeNode(value=ns):
            subj = rdf.ResourceIri(defn.iri)
            triples = [
                rdf.Triple(subj, rdf.Iri(RDF_TYPE),
                           rdf.NodeIri(rdf.Iri(SH + "NodeShape"))),
                rdf.Triple(subj, rdf.Iri(SH + "targetClass"),
                           rdf.NodeIri(defn.iri)),
            ]
            for cc in ns.common.constraints:
                triples += _common_constraint_to_triples(subj, cc)
            return triples
        case _:
            return []

def shapes_to_ntriples(sg):
    triples = []
    for defn in sg.value:
        triples += _definition_to_triples(defn)
    g = rdf.Graph(frozenset(triples))
    return "\n".join(sorted(rdf_serde.rdf_graph_to_ntriples(g).splitlines()))

shapes_nt = shapes_to_ntriples(shapes)
out_shapes = TMP_DIR / "vet-shapes.nt"
out_shapes.write_text(shapes_nt)
print(f"Wrote {len(shapes_nt.splitlines())} N-Triple lines to {out_shapes}")
print()
print("--- First 20 shape triples ---")
for line in shapes_nt.splitlines()[:20]:
    print(line)

# %%
print("=== Output summary ===")
print(f"  Property graph  — {len(lazy_graph.vertices)} vertices, {len(lazy_graph.edges)} edges")
print(f"  RDF data        — {len(data_nt.splitlines())} triples  → {out_data}")
print(f"  SHACL shapes    — {len(shapes_nt.splitlines())} triples  → {out_shapes}")
print()
print("Vertex breakdown:")
for label in sorted(by_label):
    print(f"  {label}: {len(by_label[label])}")
print()
print("Edge breakdown:")
for label in sorted(by_edge_label):
    print(f"  {label}: {len(by_edge_label[label])}")

# %% [markdown]
# ## Query with rdflib
#
# Loads the generated N-Triples into an [rdflib](https://rdflib.readthedocs.io/) `Graph` and runs SPARQL queries to verify the data.
#
# **Steps:**
# 1. Parse the data N-Triples into an rdflib graph
# 2. Parse the SHACL shapes N-Triples into a second graph
# 3. Run SPARQL queries against each graph

# %%
import rdflib

def sparql(graph, query, label):
    result = graph.query(query)
    rows = list(result)
    print(f"\n── {label} ({len(rows)} rows) ──")
    for row in rows:
        print("  ", {str(var): str(row[var]) for var in result.vars})

print("rdflib ready.")

# %% [markdown]
# ### Loading Data Triples

# %%
data_rdf = rdflib.Graph()
data_rdf.parse(str(out_data), format="nt")
print(f"Loaded {len(data_rdf)} data triples from {out_data}")

# Q1: instance counts per class
sparql(data_rdf, """
    SELECT ?class (COUNT(?s) AS ?count) WHERE {
        ?s a ?class
    } GROUP BY ?class ORDER BY DESC(?count)
""", "Instance counts per class")

# Q2: owners and their pets
sparql(data_rdf, """
    PREFIX vet: <urn:hydra:vet:>
    SELECT ?ownerName ?pet WHERE {
        ?owner vet:name ?ownerName .
        ?owner vet:owns ?pet .
    } ORDER BY ?ownerName
""", "Owners and their pets")

# %% [markdown]
# ### Loading Schema Triples (SHACL)

# %%
shapes_rdf = rdflib.Graph()
shapes_rdf.parse(str(out_shapes), format="nt")
print(f"Loaded {len(shapes_rdf)} shape triples from {out_shapes}")

# Q: list all node shapes and their property paths
sparql(shapes_rdf, """
    PREFIX sh: <http://www.w3.org/ns/shacl#>
    SELECT ?shape ?path WHERE {
        ?shape a sh:NodeShape .
        ?shape sh:property ?prop .
        ?prop sh:path ?path .
    } ORDER BY ?shape ?path
""", "Node shapes and their property paths")

# %%
