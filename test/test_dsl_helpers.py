"""Tests for the Step 3 DSL helpers.

Each test has two purposes:
1. Assert the helper produces the correct structure.
2. Assert equivalence with the hydra.dsl.terms counterpart that will replace it.

hydra 0.15 API changes reflected here:
  TermFunction(FunctionLambda(...))          -> TermLambda(Lambda(...))
  TermFunction(FunctionPrimitive(name))      -> TermVariable(name)
  TermFunction(FunctionElimination(
    EliminationRecord(Projection(...)))) -> TermProject(Projection(...))
"""
import pytest
import hydra.core as core
import hydra.pg.model as pg
import hydra.rewriting as rewriting
from hydra.core import Name, Lambda, Projection
from hydra.dsl.python import FrozenDict, Nothing
from hydra.dsl import terms as t

# ── Notebook helpers under test (updated for hydra 0.15) ─────────────────────

_TEMP = "(((temp)))"


def _app(f: core.Term, x: core.Term) -> core.Term:
    return core.TermApplication(core.Application(f, x))


def _lam(param: str, body: core.Term) -> core.Term:
    return core.TermLambda(Lambda(Name(param), Nothing(), body))


def _prim(name: str) -> core.Term:
    return core.TermVariable(Name(name))


def _var(name: str) -> core.Term:
    return core.TermVariable(Name(name))


def _str(s: str) -> core.Term:
    return core.TermLiteral(core.LiteralString(s))


def col(col_name: str) -> core.Term:
    return core.TermProject(Projection(Name(_TEMP), Name(col_name)))


def _decapitalize(s: str) -> str:
    return s[0].lower() + s[1:] if s else s


def labeled_int_id(label: str, col_name: str) -> core.Term:
    prefix = _decapitalize(label)
    col_term = col(col_name)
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
    return _lam("_", core.TermUnit())


def _replace_table(table_name: str, term: core.Term) -> core.Term:
    def f(recurse, t_):
        match t_:
            case core.TermProject(value=Projection(type_name=tn, field=fn)):
                if tn.value == _TEMP:
                    return core.TermProject(Projection(Name(table_name), fn))
                return recurse(t_)
            case _:
                return recurse(t_)
    return rewriting.rewrite_term(f, term)


def vertex_spec(table: str, label: str, id_term: core.Term,
                props: list[tuple[str, core.Term]]) -> pg.Vertex:
    return pg.Vertex(
        pg.VertexLabel(label),
        _replace_table(table, id_term),
        FrozenDict({pg.PropertyKey(k): _replace_table(table, v) for k, v in props}),
    )


def edge_spec(table: str, label: str,
              out_term: core.Term, in_term: core.Term,
              props: list[tuple[str, core.Term]] = ()) -> pg.Edge:
    return pg.Edge(
        pg.EdgeLabel(label),
        _replace_table(table, _constant_unit()),
        _replace_table(table, out_term),
        _replace_table(table, in_term),
        FrozenDict({pg.PropertyKey(k): _replace_table(table, v) for k, v in props}),
    )


# ── Tests: low-level term constructors ───────────────────────────────────────

class TestTermConstructors:
    """Each constructor must equal its hydra.dsl.terms equivalent."""

    def test_app(self):
        f, x = t.var("f"), t.int32(1)
        assert _app(f, x) == t.apply(f, x)

    def test_lam(self):
        body = t.var("x")
        assert _lam("x", body) == t.lambda_("x", body)

    def test_prim(self):
        # In hydra 0.15, primitives are represented as TermVariable
        assert _prim("hydra.lib.strings.length") == t.primitive(Name("hydra.lib.strings.length"))

    def test_var(self):
        assert _var("foo") == t.var("foo")

    def test_str(self):
        assert _str("hello") == t.string("hello")

    def test_constant_unit(self):
        assert _constant_unit() == t.lambda_("_", t.unit())


# ── Tests: col ────────────────────────────────────────────────────────────────

class TestCol:
    def test_col_equals_terms_project(self):
        assert col("owner_id") == t.project(Name(_TEMP), Name("owner_id"))

    def test_col_uses_temp_placeholder(self):
        proj = col("name").value  # TermProject.value is a Projection
        assert proj.type_name.value == _TEMP

    def test_col_field_name(self):
        proj = col("email").value
        assert proj.field.value == "email"

    def test_distinct_columns_differ(self):
        assert col("owner_id") != col("pet_id")


# ── Tests: _replace_table ─────────────────────────────────────────────────────

class TestReplaceTable:
    def test_substitutes_placeholder(self):
        result = _replace_table("owners.csv", col("owner_id"))
        assert result.value.type_name.value == "owners.csv"

    def test_removes_temp_placeholder(self):
        result = _replace_table("pets.csv", col("pet_id"))
        assert result.value.type_name.value != _TEMP

    def test_preserves_field_name(self):
        result = _replace_table("owners.csv", col("owner_name"))
        assert result.value.field.value == "owner_name"

    def test_different_tables_differ(self):
        owners = _replace_table("owners.csv", col("name"))
        pets = _replace_table("pets.csv", col("name"))
        assert owners != pets

    def test_non_projection_term_unchanged(self):
        term = t.string("unchanged")
        assert _replace_table("any.csv", term) == term


# ── Tests: labeled_int_id ─────────────────────────────────────────────────────

class TestLabeledIntId:
    def test_decapitalize(self):
        assert _decapitalize("Owner") == "owner"
        assert _decapitalize("Pet") == "pet"
        assert _decapitalize("Appointment") == "appointment"
        assert _decapitalize("") == ""

    def test_result_is_lambda_over_r(self):
        term = labeled_int_id("Owner", "owner_id")
        assert isinstance(term, core.TermLambda)
        assert term.value.parameter.value == "r"

    def test_different_labels_differ(self):
        assert labeled_int_id("Owner", "owner_id") != labeled_int_id("Pet", "pet_id")

    def test_same_inputs_equal(self):
        assert labeled_int_id("Owner", "owner_id") == labeled_int_id("Owner", "owner_id")

    def test_different_col_names_differ(self):
        assert labeled_int_id("Pet", "pet1_id") != labeled_int_id("Pet", "pet2_id")


# ── Tests: vertex_spec ────────────────────────────────────────────────────────

class TestVertexSpec:
    def _owner_vertex(self):
        return vertex_spec("owners.csv", "Owner",
            id_term=labeled_int_id("Owner", "owner_id"),
            props=[
                ("name",     col("owner_name")),
                ("email",    col("email")),
                ("afraidOf", col("afraid_of")),
            ])

    def test_label(self):
        assert self._owner_vertex().label == pg.VertexLabel("Owner")

    def test_property_keys_present(self):
        props = self._owner_vertex().properties
        assert pg.PropertyKey("name") in props
        assert pg.PropertyKey("email") in props
        assert pg.PropertyKey("afraidOf") in props

    def test_property_count(self):
        assert len(self._owner_vertex().properties) == 3

    def test_placeholder_replaced_in_properties(self):
        prop = self._owner_vertex().properties[pg.PropertyKey("name")]
        assert prop.value.type_name.value == "owners.csv"
        assert prop.value.type_name.value != _TEMP

    def test_different_labels_differ(self):
        owner = vertex_spec("owners.csv", "Owner",
            id_term=labeled_int_id("Owner", "owner_id"), props=[])
        pet = vertex_spec("pets.csv", "Pet",
            id_term=labeled_int_id("Pet", "pet_id"), props=[])
        assert owner.label != pet.label


# ── Tests: edge_spec ─────────────────────────────────────────────────────────

class TestEdgeSpec:
    def _owns_edge(self):
        return edge_spec("pets.csv", "owns",
            out_term=labeled_int_id("Owner", "owner_id"),
            in_term=labeled_int_id("Pet", "pet_id"))

    def _friendswith_edge(self):
        return edge_spec("pet_friendships.csv", "friendsWith",
            out_term=labeled_int_id("Pet", "pet1_id"),
            in_term=labeled_int_id("Pet", "pet2_id"),
            props=[("bondingActivity", col("bonding_activity"))])

    def test_label(self):
        assert self._owns_edge().label == pg.EdgeLabel("owns")

    def test_out_and_in_differ(self):
        e = self._owns_edge()
        assert e.out != e.in_

    def test_no_props(self):
        assert len(self._owns_edge().properties) == 0

    def test_with_props(self):
        e = self._friendswith_edge()
        assert pg.PropertyKey("bondingActivity") in e.properties

    def test_id_is_constant_unit(self):
        e = self._owns_edge()
        assert e.id == t.lambda_("_", t.unit())

    def test_placeholder_replaced_in_property(self):
        prop = self._friendswith_edge().properties[pg.PropertyKey("bondingActivity")]
        assert prop.value.type_name.value == "pet_friendships.csv"
        assert prop.value.type_name.value != _TEMP
