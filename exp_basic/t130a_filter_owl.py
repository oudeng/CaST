#!/usr/bin/env python
"""T13.0a -- build the OWL file a leakage-free protocol is allowed to see.

OWL2Vec* reads an ontology, not an edge list, so handing it the published OWL
under `inductive` or `edge_holdout` would let it train on exactly the edges the
protocol exists to withhold. The other structural families avoid this because
step 04 feeds them `edges_train.csv`; this script is the OWL equivalent.

  inductive      the test concepts are absent from the graph and the index, so
                 every triple mentioning one is dropped
  edge_holdout   the test concepts stay indexable but the edges whose child is a
                 test concept are gone, so only those rdfs:subClassOf triples
                 are dropped

The run directory itself defines the split, so the filter cannot drift from what
the rest of the pipeline did. Afterwards the surviving is-a edges are compared
against `edges_train.csv`; a mismatch is an error, not a warning.

Writes the filtered ontology and reports/phase13/owl_filter.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from rdflib import RDF, RDFS, OWL, BNode, Graph, URIRef

OUT = Path("CAST_ROOT/reports/phase13")
OBO = "http://purl.obolibrary.org/obo/"


def iri(curie: str) -> URIRef:
    return URIRef(OBO + curie.replace(":", "_"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owl", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--protocol", required=True, choices=["inductive", "edge_holdout"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run = Path(args.run)

    sp = json.loads((run / "splits.json").read_text(encoding="utf-8"))
    test = set(sp["test"])
    print(f"[split] {len(test)} test concepts")

    g = Graph()
    print(f"[parse] {args.owl}")
    g.parse(args.owl)
    print(f"  {len(g):,} triples")

    test_iris = {iri(t) for t in test}
    drop = set()
    if args.protocol == "inductive":
        # A held-out concept can appear deep inside a class expression, which OWL
        # serialises as a chain of blank nodes. Deleting one triple out of such a
        # chain leaves a truncated rdf:List, and owlready2 dies on it later with
        # "cannot unpack non-iterable NoneType". So taint propagates *upwards
        # through blank nodes only*: any blank node that mentions a tainted node
        # is itself tainted, to a fixpoint, which removes whole axioms rather
        # than gutting them. A named class pointing at a tainted blank node keeps
        # its identity and loses just that one axiom.
        tainted = set(test_iris)
        while True:
            grew = False
            for s, p, o in g:
                if o in tainted and isinstance(s, BNode) and s not in tainted:
                    tainted.add(s)
                    grew = True
            if not grew:
                break
        for s, p, o in g:
            if s in tainted or o in tainted:
                drop.add((s, p, o))
        n_bnode = sum(1 for t in tainted if isinstance(t, BNode))
        print(f"[taint] {len(test_iris):,} test classes pulled in "
              f"{n_bnode:,} blank nodes of the axioms that mention them")
    else:
        for s, o in g.subject_objects(RDFS.subClassOf):
            if s in test_iris and not isinstance(o, BNode):
                drop.add((s, RDFS.subClassOf, o))
    for t in drop:
        g.remove(t)
    print(f"[filter] removed {len(drop):,} triples -> {len(g):,} remain")

    # a dangling rdf:List is exactly the failure this filter has to avoid, so
    # check for one rather than discover it an hour later inside OWL2Vec*
    dangling = [b for b in set(g.subjects(RDF.rest, None))
                if g.value(b, RDF.first) is None]
    if dangling:
        raise SystemExit(f"ERROR: {len(dangling)} list cells lost their rdf:first; "
                         f"the filtered ontology would break any OWL parser")

    # the surviving is-a edges must be exactly the ones the pipeline trained on
    surviving = set()
    for s, o in g.subject_objects(RDFS.subClassOf):
        if isinstance(o, URIRef) and str(s).startswith(OBO) and str(o).startswith(OBO):
            surviving.add((str(s), str(o)))
    # edges_train.csv holds node *indices* into nodes.jsonl, not CURIEs
    ids = [json.loads(l)["id"] for l in (run / "nodes.jsonl").open(encoding="utf-8")]
    et = run / ("edges_train.csv" if (run / "edges_train.csv").exists() else "edges.csv")
    e = pd.read_csv(et)
    expected = {(str(iri(ids[int(c)])), str(iri(ids[int(p_)])))
                for p_, c in zip(e["parent"], e["child"])}
    only_owl = surviving - expected
    only_run = expected - surviving
    print(f"[check] is-a edges: OWL {len(surviving):,}, run {len(expected):,}, "
          f"OWL-only {len(only_owl):,}, run-only {len(only_run):,}")
    if only_run:
        raise SystemExit(
            f"ERROR: {len(only_run)} edges the pipeline trained on are missing from the "
            f"filtered OWL; the two are not the same graph. Example: {list(only_run)[:2]}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    g.serialize(destination=args.out, format="xml")
    print(f"[write] {args.out}")

    row = {"owl": args.owl, "run": str(run), "protocol": args.protocol,
           "n_test": len(test), "triples_removed": len(drop), "triples_left": len(g),
           "isa_owl": len(surviving), "isa_run": len(expected),
           "isa_owl_only": len(only_owl), "out": args.out}
    f = OUT / "owl_filter.csv"
    df = pd.concat([pd.read_csv(f), pd.DataFrame([row])]) if f.exists() \
        else pd.DataFrame([row])
    df.to_csv(f, index=False)


if __name__ == "__main__":
    main()
