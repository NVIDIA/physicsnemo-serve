/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use scicomp_rq::{Message, Output, QueueManager};

#[path = "../../worker-runtime/tests/support/mod.rs"]
mod support;

async fn retained_ids(qm: &QueueManager, stream: &str) -> Vec<String> {
    let rows: redis::streams::StreamRangeReply = redis::cmd("XRANGE")
        .arg((stream, "-", "+"))
        .query_async(&mut qm.connection())
        .await
        .unwrap();
    rows.ids.into_iter().map(|row| row.id).collect()
}

#[tokio::test]
async fn committed_native_marker_has_bounded_retention_without_duplicate_outputs() {
    let (_redis, qm) = support::spawn_test_queue_manager("bounded native completion").await;
    let mut conn = qm.connection();
    let stream = "execute";
    let group = "native";
    let consumer = "worker";
    let _: () = redis::cmd("XGROUP")
        .arg(("CREATE", stream, group, "0", "MKSTREAM"))
        .query_async(&mut conn)
        .await
        .unwrap();
    let id: String = redis::cmd("XADD")
        .arg((stream, "*", "run_id", "run", "payload", "{}"))
        .query_async(&mut conn)
        .await
        .unwrap();
    let _: redis::Value = redis::cmd("XREADGROUP")
        .arg(("GROUP", group, consumer, "STREAMS", stream, ">"))
        .query_async(&mut conn)
        .await
        .unwrap();
    let message = Message::new(&id, stream, group, "run", "{}", "execute");
    let marker = format!(
        "native-attempt:{}:{stream}:{}:{group}:{}:{id}",
        stream.len(),
        group.len(),
        id.len()
    );
    assert_eq!(
        qm.begin_attempt(&message, consumer, "claim").await.unwrap(),
        None
    );
    let pending_ttl: i64 = redis::cmd("TTL")
        .arg(&marker)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(pending_ttl, -1, "active attempts must remain fenced");
    let outputs = [Output::new("release", "{}"), Output::new("results", "{}")];
    let committed = qm
        .complete_attempt(&message, &outputs, consumer, "claim")
        .await
        .unwrap();
    let ttl: i64 = redis::cmd("TTL")
        .arg(&marker)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert!(
        (7000..=7200).contains(&ttl),
        "committed marker TTL was {ttl}"
    );
    assert_eq!(
        qm.complete_attempt(&message, &outputs, consumer, "claim")
            .await
            .unwrap(),
        committed,
        "a lost reply must replay the original output IDs"
    );
    let _: () = redis::cmd("PEXPIREAT")
        .arg((&marker, 1))
        .query_async(&mut conn)
        .await
        .unwrap();
    let error = qm
        .complete_attempt(&message, &outputs, consumer, "claim")
        .await
        .unwrap_err();
    assert!(error.to_string().contains("SOURCE_MESSAGE_NOT_PENDING"));
    for output in outputs {
        let len: u64 = redis::cmd("XLEN")
            .arg(output.stream())
            .query_async(&mut conn)
            .await
            .unwrap();
        assert_eq!(len, 1, "expired markers must never allow duplicate output");
    }
}

#[tokio::test]
async fn native_history_prunes_only_old_acknowledged_data_during_memory_pressure() {
    let (_redis, qm) = support::spawn_test_queue_manager("native Redis history").await;
    let mut conn = qm.connection();
    let legacy = "native-attempt:7:execute:6:native:3:1-0";
    let legacy_unknown = "native-attempt:7:execute:6:native:3:2-0";
    let active = "native-attempt:7:execute:6:native:3:3-0";
    let unrelated = "native-attempt:13:other:execute:6:native:3:1-0";
    let audit_first = format!(
        "{}-0",
        chrono::Utc::now().timestamp_millis() - 60 * 60 * 1000
    );
    let audit_last = format!("{}-0", chrono::Utc::now().timestamp_millis());
    // Use one entry per node to make Redis' approximate trimming deterministic.
    let _: () = redis::pipe()
        .cmd("CONFIG")
        .arg(("SET", "stream-node-max-entries", 1))
        .ignore()
        .cmd("XADD")
        .arg(("execute", "1-0", "payload", "{}"))
        .ignore()
        .cmd("XADD")
        .arg(("execute", "2-0", "payload", "{}"))
        .ignore()
        .cmd("XADD")
        .arg(("execute", "3-0", "payload", "{}"))
        .ignore()
        .cmd("XADD")
        .arg(("execute", "4-0", "payload", "{}"))
        .ignore()
        .cmd("XGROUP")
        .arg(("CREATE", "execute", "native", "0"))
        .ignore()
        .cmd("XGROUP")
        .arg(("CREATE", "execute", "observer", "0"))
        .ignore()
        .cmd("XREADGROUP")
        .arg((
            "GROUP", "native", "a", "COUNT", 3, "STREAMS", "execute", ">",
        ))
        .ignore()
        .cmd("XREADGROUP")
        .arg((
            "GROUP", "observer", "b", "COUNT", 2, "STREAMS", "execute", ">",
        ))
        .ignore()
        .cmd("XACK")
        .arg(("execute", "native", "1-0", "2-0"))
        .ignore()
        .cmd("XACK")
        .arg(("execute", "observer", "1-0"))
        .ignore()
        .cmd("XADD")
        .arg(("results", "1-0", "payload", "{}"))
        .ignore()
        .cmd("XADD")
        .arg(("results", "2-0", "payload", "{}"))
        .ignore()
        .cmd("XADD")
        .arg(("results", "3-0", "payload", "{}"))
        .ignore()
        .cmd("XGROUP")
        .arg(("CREATE", "results", "reader", "0"))
        .ignore()
        .cmd("XREADGROUP")
        .arg((
            "GROUP", "reader", "c", "COUNT", 2, "STREAMS", "results", ">",
        ))
        .ignore()
        .cmd("XACK")
        .arg(("results", "reader", "1-0", "2-0"))
        .ignore()
        .cmd("XADD")
        .arg(("ungrouped", "1-0", "payload", "{}"))
        .ignore()
        .cmd("XADD")
        .arg(("qualification:results", &audit_first, "payload", "{}"))
        .ignore()
        .cmd("XADD")
        .arg(("qualification:results", &audit_last, "payload", "{}"))
        .ignore()
        .cmd("XGROUP")
        .arg(("CREATE", "qualification:results", "auditor", &audit_last))
        .ignore()
        .cmd("HSET")
        .arg((legacy, "state", "committed", "ids", r#"["1-0","2-0"]"#))
        .ignore()
        .cmd("HSET")
        .arg((legacy_unknown, "state", "committed", "ids", "unknown"))
        .ignore()
        .cmd("HSET")
        .arg((active, "state", "active"))
        .ignore()
        .cmd("HSET")
        .arg((unrelated, "state", "committed", "ids", r#"["1-0"]"#))
        .ignore()
        .cmd("CONFIG")
        .arg(("SET", "maxmemory-policy", "noeviction"))
        .ignore()
        .cmd("CONFIG")
        .arg(("SET", "maxmemory", 1))
        .ignore()
        .query_async(&mut conn)
        .await
        .unwrap();
    let streams = ["execute", "results", "ungrouped", "qualification:results"].map(str::to_owned);
    let mut cursor = 0;
    loop {
        cursor = qm.prune_native_history(&streams, cursor).await.unwrap();
        if cursor == 0 {
            break;
        }
    }
    assert_eq!(retained_ids(&qm, "execute").await, ["2-0", "3-0", "4-0"]);
    assert_eq!(retained_ids(&qm, "results").await, ["2-0", "3-0"]);
    assert_eq!(retained_ids(&qm, "ungrouped").await, ["1-0"]);
    assert_eq!(
        retained_ids(&qm, "qualification:results").await,
        [audit_first, audit_last]
    );
    let ttl: i64 = redis::cmd("TTL")
        .arg(legacy)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(ttl, -2, "the legacy marker is older than the retry window");
    let ttl: i64 = redis::cmd("TTL")
        .arg(legacy_unknown)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert!(
        (7000..=7200).contains(&ttl),
        "undated committed marker TTL was {ttl}"
    );
    let ttl: i64 = redis::cmd("TTL")
        .arg(active)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(ttl, -1);
    let ttl: i64 = redis::cmd("TTL")
        .arg(unrelated)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(ttl, -1, "another deployment's marker retains its policy");
}

#[tokio::test]
async fn history_pruning_advances_with_large_redis_stream_nodes() {
    let (_redis, qm) = support::spawn_test_queue_manager("large native stream nodes").await;
    let mut conn = qm.connection();
    let stream = "execute";
    let _: () = redis::pipe()
        .cmd("CONFIG")
        .arg(("SET", "stream-node-max-bytes", 0))
        .ignore()
        .cmd("CONFIG")
        .arg(("SET", "stream-node-max-entries", 5000))
        .ignore()
        .query_async(&mut conn)
        .await
        .unwrap();
    for first in (1..=5000).step_by(100) {
        let mut batch = redis::pipe();
        for id in first..first + 100 {
            batch
                .cmd("XADD")
                .arg((stream, format!("{id}-0"), "payload", "{}"))
                .ignore();
        }
        let _: () = batch.query_async(&mut conn).await.unwrap();
    }
    let _: () = redis::pipe()
        .cmd("XADD")
        .arg((stream, "5001-0", "payload", "{}"))
        .ignore()
        .cmd("XGROUP")
        .arg(("CREATE", stream, "native", "5001-0"))
        .ignore()
        .query_async(&mut conn)
        .await
        .unwrap();
    qm.prune_native_history(&[stream.to_owned()], 0)
        .await
        .unwrap();
    let retained = retained_ids(&qm, stream).await;
    assert_eq!(retained.len(), 1, "only the boundary entry should remain");
    assert_eq!(retained[0], "5001-0");
}
