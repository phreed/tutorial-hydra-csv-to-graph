"""Tests for the Step 8 RDF serialization helpers.

The hand-rolled _iri_nt / _resource_nt / _node_nt / graph_to_ntriples functions
are replaced by hydra.rdf.serde.rdf_graph_to_ntriples. These tests assert:
1. The old helpers produce correctly-formed N-Triple strings.
2. rdf_graph_to_ntriples produces the same set of triples (modulo sort order).
"""
import pytest
import hydra.rdf.syntax as rdf
import hydra.rdf.serde as rdf_serde
import hydra.rdf.utils as rdf_utils
import hydra.core as core
from hydra.dsl.python import Nothing

DEMO_NS = "urn:hydra:vet:"
XSD = "http://www.w3.org/2001/XMLSchema#"

# ── Old hand-rolled helpers (verbatim from Step 8, module paths updated) ──────

def _iri_nt(iri: rdf.Iri) -> str:
    return f"<{iri.value}>"

def _resource_nt(r) -> str:
    match r:
        case rdf.ResourceIri(value=iri): return _iri_nt(iri)
        case rdf.ResourceBnode(value=b): return f"_:{b.value}"

def _node_nt(n) -> str:
    match n:
        case rdf.NodeIri(value=iri):   return _iri_nt(iri)
        case rdf.NodeBnode(value=b):   return f"_:{b.value}"
        case rdf.NodeLiteral(value=l):
            esc = l.lexical_form.replace('\\','\\\\').replace('"','\\"').replace('\n','\\n')
            return f'"{esc}"^^{_iri_nt(l.datatype_iri)}'

def graph_to_ntriples(g: rdf.Graph) -> str:
    lines = sorted({f"{_resource_nt(t.subject)} {_iri_nt(t.predicate)} {_node_nt(t.object)} ."
                    for t in g.value})
    return "\n".join(lines)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _iri(path: str) -> rdf.Iri:
    return rdf.Iri(DEMO_NS + path)

def _xsd_string_literal(s: str) -> rdf.Literal:
    return rdf.Literal(s, rdf.Iri(XSD + "string"), Nothing())

def _simple_graph() -> rdf.Graph:
    """A minimal two-triple graph: owner_1 rdf:type Owner; owner_1 name "Alice"."""
    rdf_type = rdf.Iri("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
    subj = rdf.ResourceIri(_iri("vertex:owner_1"))
    return rdf.Graph(frozenset([
        rdf.Triple(subj, rdf_type,      rdf.NodeIri(_iri("Owner"))),
        rdf.Triple(subj, _iri("name"),  rdf.NodeLiteral(_xsd_string_literal("Alice"))),
    ]))


# ── Tests: _iri_nt ────────────────────────────────────────────────────────────

class TestIriNt:
    def test_wraps_in_angle_brackets(self):
        iri = rdf.Iri("urn:hydra:vet:Owner")
        assert _iri_nt(iri) == "<urn:hydra:vet:Owner>"

    def test_preserves_full_iri(self):
        iri = rdf.Iri("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
        assert _iri_nt(iri) == "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>"


# ── Tests: _resource_nt ───────────────────────────────────────────────────────

class TestResourceNt:
    def test_iri_resource(self):
        r = rdf.ResourceIri(rdf.Iri("urn:hydra:vet:vertex:owner_1"))
        assert _resource_nt(r) == "<urn:hydra:vet:vertex:owner_1>"

    def test_bnode_resource(self):
        r = rdf.ResourceBnode(rdf.BlankNode("b0"))
        assert _resource_nt(r) == "_:b0"


# ── Tests: _node_nt ───────────────────────────────────────────────────────────

class TestNodeNt:
    def test_iri_node(self):
        n = rdf.NodeIri(rdf.Iri("urn:hydra:vet:Owner"))
        assert _node_nt(n) == "<urn:hydra:vet:Owner>"

    def test_bnode_node(self):
        n = rdf.NodeBnode(rdf.BlankNode("b1"))
        assert _node_nt(n) == "_:b1"

    def test_string_literal_node(self):
        n = rdf.NodeLiteral(_xsd_string_literal("Alice"))
        assert _node_nt(n) == f'"Alice"^^<{XSD}string>'

    def test_literal_escapes_backslash(self):
        n = rdf.NodeLiteral(_xsd_string_literal("a\\b"))
        assert _node_nt(n) == f'"a\\\\b"^^<{XSD}string>'

    def test_literal_escapes_double_quote(self):
        n = rdf.NodeLiteral(_xsd_string_literal('say "hi"'))
        assert _node_nt(n) == f'"say \\"hi\\""^^<{XSD}string>'

    def test_literal_escapes_newline(self):
        n = rdf.NodeLiteral(_xsd_string_literal("line1\nline2"))
        assert _node_nt(n) == f'"line1\\nline2"^^<{XSD}string>'


# ── Tests: graph_to_ntriples vs rdf_graph_to_ntriples ────────────────────────

class TestGraphToNtriples:
    def test_produces_valid_ntriples_lines(self):
        nt = graph_to_ntriples(_simple_graph())
        lines = nt.splitlines()
        assert len(lines) == 2
        for line in lines:
            assert line.endswith(" .")

    def test_output_is_sorted(self):
        nt = graph_to_ntriples(_simple_graph())
        lines = nt.splitlines()
        assert lines == sorted(lines)

    def test_same_triples_as_rdf_serde(self):
        """rdf_graph_to_ntriples must produce the same set of triples."""
        g = _simple_graph()
        old_triples = set(graph_to_ntriples(g).splitlines())
        new_triples = set(rdf_serde.rdf_graph_to_ntriples(g).splitlines())
        assert old_triples == new_triples

    def test_type_triple_present(self):
        nt = graph_to_ntriples(_simple_graph())
        assert "<urn:hydra:vet:vertex:owner_1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <urn:hydra:vet:Owner> ." in nt

    def test_literal_triple_present(self):
        nt = graph_to_ntriples(_simple_graph())
        assert f'<urn:hydra:vet:vertex:owner_1> <urn:hydra:vet:name> "Alice"^^<{XSD}string> .' in nt

    def test_empty_graph_is_empty_string(self):
        empty = rdf.Graph(frozenset())
        assert graph_to_ntriples(empty) == ""
        assert rdf_serde.rdf_graph_to_ntriples(empty).strip() == ""

    def test_deduplicates_triples(self):
        """Duplicate triples in source must appear only once in output."""
        subj = rdf.ResourceIri(_iri("vertex:pet_1"))
        triple = rdf.Triple(subj, _iri("name"), rdf.NodeLiteral(_xsd_string_literal("Fiver")))
        # frozenset naturally deduplicates
        g = rdf.Graph(frozenset([triple, triple]))
        lines = graph_to_ntriples(g).splitlines()
        assert len(lines) == 1


# ── Tests: encode_literal (rdf_utils) ────────────────────────────────────────

class TestEncodeLiteral:
    """rdf_utils.encode_literal converts hydra core literals to rdf.Literal."""

    def test_string_literal(self):
        lit = core.LiteralString("Fiver")
        result = rdf_utils.encode_literal(lit)
        assert result.lexical_form == "Fiver"
        assert result.datatype_iri.value == XSD + "string"

    def test_int32_literal(self):
        lit = core.LiteralInteger(core.IntegerValueInt32(42))
        result = rdf_utils.encode_literal(lit)
        assert result.lexical_form == "42"
        assert result.datatype_iri.value == XSD + "int"

    def test_boolean_true(self):
        lit = core.LiteralBoolean(True)
        result = rdf_utils.encode_literal(lit)
        assert result.lexical_form == "true"
        assert result.datatype_iri.value == XSD + "boolean"

    def test_boolean_false(self):
        lit = core.LiteralBoolean(False)
        result = rdf_utils.encode_literal(lit)
        assert result.lexical_form == "false"
