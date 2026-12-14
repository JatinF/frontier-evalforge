package com.evalforge.runner;

import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.ArrayList;

/**
 * Reference Java backend verification utilities for Frontier EvalForge.
 */
public final class SolutionRunner {

    private SolutionRunner() {
    }

    public static int sumAbove(int[] nums, int threshold) {
        if (nums == null) {
            return 0;
        }
        int total = 0;
        for (int n : nums) {
            if (n > threshold) {
                total += n;
            }
        }
        return total;
    }

    public static List<String> deduplicateWithRateLimit(
            List<Map<String, String>> events,
            int maxPerUser
    ) {
        List<String> accepted = new ArrayList<>();
        if (events == null || maxPerUser <= 0) {
            return accepted;
        }
        Set<String> seenRequests = new HashSet<>();
        Map<String, Integer> userCounts = new HashMap<>();
        for (Map<String, String> event : events) {
            String requestId = event.get("request_id");
            String userId = event.get("user_id");
            if (requestId == null || userId == null) {
                continue;
            }
            if (!seenRequests.add(requestId)) {
                continue;
            }
            int current = userCounts.getOrDefault(userId, 0);
            if (current >= maxPerUser) {
                continue;
            }
            userCounts.put(userId, current + 1);
            accepted.add(requestId);
        }
        return accepted;
    }
}
