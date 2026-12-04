import io

p = 'src/mcp/servers/tasks/local/search/tables.py'
src = io.open(p, encoding='utf-8').read()

addition = '''

# =============================================================================
# DOCUMENT COVERAGE
# =============================================================================

GRAPH_FILENAME = "graph.sqlite3"


def open_graph_readonly(db_path: str) -> sqlite3.Connection:
    if not os.path.exists(db_path):
        raise ValueError(
            "no entity graph at {}; the corpus holds no indexed document"
            .format(db_path))
    uri = "file:{}?mode=ro".format(os.path.abspath(db_path))
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only=1")
    except sqlite3.DatabaseError:
        pass
    return conn


def coverage(db_path: str, query: str, limit: int = 50) -> Dict[str, Any]:
    """Which DOCUMENTS mention ``query``, and where -- not which passage.

    This is the question ranked retrieval cannot answer at any ``top_k``.
    Measured on a 169-chunk corpus, ``local_search`` for "which documents
    mention Bisection" returns four chunks from the deck and never names the
    workbook, which holds four Bisection mentions and a Bisection sheet.
    Ranking passages is bounded by whichever file repeats the word most.

    Exact key first, then substring, so ``Bisection`` finds ``sheet Bisection``.
    """
    wanted = " ".join((query or "").split()).casefold()
    if not wanted:
        raise ValueError("empty query")
    conn = open_graph_readonly(db_path)
    try:
        rows = conn.execute(
            "SELECT entity_id, key, name, kind, doc_count FROM entities "
            "WHERE key = ? OR key LIKE ? "
            "ORDER BY (key = ?) DESC, doc_count DESC, name LIMIT ?",
            (wanted, "%" + wanted + "%", wanted,
             max(1, min(int(limit or 50), 200)))).fetchall()
        out = []
        for row in rows:
            mentions = conn.execute(
                "SELECT source, locator, SUM(count) AS n FROM mentions "
                "WHERE entity_id=? GROUP BY source, locator "
                "ORDER BY n DESC, source LIMIT 40",
                (row["entity_id"],)).fetchall()
            by_doc: Dict[str, Any] = {}
            for m in mentions:
                entry = by_doc.setdefault(m["source"], {
                    "source": m["source"], "count": 0, "where": []})
                entry["count"] += m["n"] or 0
                if m["locator"]:
                    entry["where"].append({"locator": m["locator"],
                                           "count": m["n"] or 0})
            out.append({
                "entity": row["name"],
                "kind": row["kind"],
                "doc_count": row["doc_count"],
                "documents": sorted(by_doc.values(),
                                    key=lambda d: -d["count"]),
            })
        return {"query": query, "matches": out, "total_matches": len(out)}
    finally:
        conn.close()


def related(db_path: str, query: str, depth: int = 1,
            limit: int = 20) -> Dict[str, Any]:
    """Entities that travel with ``query``, by a recursive CTE over edges."""
    wanted = " ".join((query or "").split()).casefold()
    if not wanted:
        raise ValueError("empty query")
    hops = max(1, min(int(depth or 1), 3))
    conn = open_graph_readonly(db_path)
    try:
        row = conn.execute("SELECT entity_id, name FROM entities WHERE key=?",
                           (wanted,)).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT entity_id, name FROM entities WHERE key LIKE ? LIMIT 1",
                ("%" + wanted + "%",)).fetchone()
        if row is None:
            return {"query": query, "entity": "", "related": [],
                    "total_related": 0}
        sql = (
            "WITH RECURSIVE walk(id, dist) AS ("
            "  SELECT ?, 0"
            "  UNION"
            "  SELECT CASE WHEN e.src_id = walk.id THEN e.dst_id ELSE e.src_id END,"
            "         walk.dist + 1"
            "  FROM edges e JOIN walk ON e.src_id = walk.id OR e.dst_id = walk.id"
            "  WHERE walk.dist < ?"
            ") "
            "SELECT x.entity_id, x.name, x.kind, x.doc_count, MIN(w.dist) AS dist,"
            "       MAX(e.weight) AS weight "
            "FROM walk w "
            "JOIN entities x ON x.entity_id = w.id "
            "LEFT JOIN edges e ON (e.src_id = ? AND e.dst_id = w.id) "
            "                  OR (e.dst_id = ? AND e.src_id = w.id) "
            "WHERE w.dist > 0 "
            "GROUP BY x.entity_id ORDER BY dist, weight DESC, doc_count DESC "
            "LIMIT ?")
        rows = conn.execute(sql, (row["entity_id"], hops, row["entity_id"],
                                  row["entity_id"],
                                  max(1, min(int(limit or 20), 100)))).fetchall()
        return {"query": query, "entity": row["name"],
                "related": [{"entity": r["name"], "kind": r["kind"],
                             "distance": r["dist"],
                             "doc_count": r["doc_count"],
                             "shared_documents": r["weight"]} for r in rows],
                "total_related": len(rows)}
    finally:
        conn.close()
'''

io.open(p, 'a', encoding='utf-8').write(addition)
print('appended', len(addition), 'chars')
