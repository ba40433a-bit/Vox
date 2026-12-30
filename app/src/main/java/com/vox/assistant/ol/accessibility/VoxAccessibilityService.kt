package com.vox.assistant.ol.accessibility

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.app.KeyguardManager
import android.graphics.Path
import android.os.Build
import android.os.Bundle
import android.util.DisplayMetrics
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import com.vox.assistant.ol.command.VoxGlobalNavigation
import com.vox.assistant.ol.command.VoxLanguageNormalizer
import com.vox.assistant.ol.command.VoxScrollDirection
import java.util.ArrayDeque
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * User-enabled OL-owned Android [AccessibilityService] providing general,
 * app-independent UI inspection and control across permitted Android apps.
 *
 * Security & safety guarantees:
 * - Strictly refuses to act while the device keyguard/lock screen is active.
 * - Never reads, logs, summarizes, or auto-types into password fields.
 * - Bounded DFS traversal prevents runaway memory/CPU on deep view trees.
 * - Flags ambiguous target matches ([VoxUiActionResult.AmbiguousTarget]) rather
 *   than guessing, especially for destructive controls.
 * - Never bypasses Android permissions, DRM/FLAG_SECURE surfaces, or OS security prompts.
 */
class VoxAccessibilityService : AccessibilityService() {

    @Volatile
    private var foregroundPackage: String? = null

    override fun onServiceConnected() {
        super.onServiceConnected()
        VoxAccessibilityBridge.attachService(this)
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        if (event == null) return
        if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) {
            val pkg = event.packageName?.toString()?.takeIf { it.isNotBlank() }
            if (pkg != null && pkg != foregroundPackage) {
                foregroundPackage = pkg
                VoxAccessibilityBridge.notifyForegroundPackage(pkg)
            }
        }
    }

    override fun onInterrupt() {
        // Nothing persistent held outside the live accessibility tree.
    }

    override fun onUnbind(intent: android.content.Intent?): Boolean {
        VoxAccessibilityBridge.detachService(this)
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        VoxAccessibilityBridge.detachService(this)
        super.onDestroy()
    }

    internal fun currentForegroundPackage(): String? {
        val root = rootInActiveWindow
        return try {
            root?.packageName?.toString() ?: foregroundPackage
        } finally {
            recycleCompat(root)
        }
    }

    internal fun isProtectedSurfaceActive(): Boolean {
        val km = getSystemService(KeyguardManager::class.java)
        return km?.isKeyguardLocked == true
    }

    internal fun executeGlobalNavigation(navigation: VoxGlobalNavigation): VoxUiActionResult {
        if (navigation != VoxGlobalNavigation.BACK &&
            navigation != VoxGlobalNavigation.HOME &&
            navigation != VoxGlobalNavigation.LOCK_SCREEN &&
            isProtectedSurfaceActive()
        ) {
            return VoxUiActionResult.ProtectedSurface("Device is locked; unlock manually to perform this action.")
        }

        val actionId = when (navigation) {
            VoxGlobalNavigation.BACK -> GLOBAL_ACTION_BACK
            VoxGlobalNavigation.HOME -> GLOBAL_ACTION_HOME
            VoxGlobalNavigation.RECENTS -> GLOBAL_ACTION_RECENTS
            VoxGlobalNavigation.NOTIFICATIONS -> GLOBAL_ACTION_NOTIFICATIONS
            VoxGlobalNavigation.QUICK_SETTINGS -> GLOBAL_ACTION_QUICK_SETTINGS
            VoxGlobalNavigation.LOCK_SCREEN -> {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    GLOBAL_ACTION_LOCK_SCREEN
                } else {
                    return VoxUiActionResult.Unavailable("Lock screen action requires Android 9 (API 28) or newer.")
                }
            }
            VoxGlobalNavigation.SCREENSHOT -> {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    GLOBAL_ACTION_TAKE_SCREENSHOT
                } else {
                    return VoxUiActionResult.Unavailable("Screenshot action requires Android 9 (API 28) or newer.")
                }
            }
        }

        val ok = performGlobalAction(actionId)
        val label = navigation.name.lowercase().replace('_', ' ')
        return if (ok) {
            VoxUiActionResult.Succeeded(
                summary = "Performed $label",
                foregroundPackage = foregroundPackage
            )
        } else {
            VoxUiActionResult.Failed("Android rejected global action: $label")
        }
    }

    internal fun clickByLabel(targetLabel: String, longClick: Boolean): VoxUiActionResult {
        if (isProtectedSurfaceActive()) {
            return VoxUiActionResult.ProtectedSurface("Screen is locked. Unlock manually before interacting with controls.")
        }
        val root = rootInActiveWindow
            ?: return VoxUiActionResult.Unavailable("Active window content is unavailable.")
        val ownedNodes = mutableListOf<AccessibilityNodeInfo>()
        try {
            val matches = findMatchingNodes(root, targetLabel, ownedNodes)
            if (matches.isEmpty()) {
                return VoxUiActionResult.TargetNotFound(targetLabel)
            }
            val bestScore = matches.first().score
            val topMatches = matches.filter { bestScore - it.score <= AMBIGUITY_SCORE_MARGIN }
            if (topMatches.size > 1) {
                val labels = topMatches.map { it.displayLabel }.distinct().take(4)
                return VoxUiActionResult.AmbiguousTarget(targetLabel, labels)
            }

            val chosen = topMatches.first()
            val actionable = findActionableAncestor(
                start = chosen.node,
                longClick = longClick,
                ownedNodes = ownedNodes
            ) ?: return VoxUiActionResult.Failed("Matched \"${chosen.displayLabel}\", but it is not clickable.")

            val action = if (longClick) {
                AccessibilityNodeInfo.ACTION_LONG_CLICK
            } else {
                AccessibilityNodeInfo.ACTION_CLICK
            }
            val ok = actionable.performAction(action)
            val verb = if (longClick) "Long-pressed" else "Clicked"
            return if (ok) {
                VoxUiActionResult.Succeeded(
                    summary = "$verb \"${chosen.displayLabel}\"",
                    matchedLabel = chosen.displayLabel,
                    foregroundPackage = root.packageName?.toString()
                )
            } else {
                VoxUiActionResult.Failed("Could not perform $verb on \"${chosen.displayLabel}\".")
            }
        } finally {
            ownedNodes.forEach { recycleCompat(it) }
            recycleCompat(root)
        }
    }

    internal fun focusByLabel(targetLabel: String): VoxUiActionResult {
        if (isProtectedSurfaceActive()) {
            return VoxUiActionResult.ProtectedSurface("Screen is locked. Unlock manually before focusing controls.")
        }
        val root = rootInActiveWindow
            ?: return VoxUiActionResult.Unavailable("Active window content is unavailable.")
        val ownedNodes = mutableListOf<AccessibilityNodeInfo>()
        try {
            val matches = findMatchingNodes(root, targetLabel, ownedNodes)
            if (matches.isEmpty()) return VoxUiActionResult.TargetNotFound(targetLabel)
            val chosen = matches.first()
            val ok = chosen.node.performAction(AccessibilityNodeInfo.ACTION_FOCUS) ||
                chosen.node.performAction(AccessibilityNodeInfo.ACTION_ACCESSIBILITY_FOCUS)
            return if (ok) {
                VoxUiActionResult.Succeeded(
                    summary = "Focused \"${chosen.displayLabel}\"",
                    matchedLabel = chosen.displayLabel,
                    foregroundPackage = root.packageName?.toString()
                )
            } else {
                VoxUiActionResult.Failed("Could not focus \"${chosen.displayLabel}\".")
            }
        } finally {
            ownedNodes.forEach { recycleCompat(it) }
            recycleCompat(root)
        }
    }

    internal fun inputText(
        text: String,
        targetLabel: String?,
        append: Boolean
    ): VoxUiActionResult {
        if (isProtectedSurfaceActive()) {
            return VoxUiActionResult.ProtectedSurface("Screen is locked. Unlock manually before typing.")
        }
        val root = rootInActiveWindow
            ?: return VoxUiActionResult.Unavailable("Active window content is unavailable.")
        val ownedNodes = mutableListOf<AccessibilityNodeInfo>()
        try {
            val editableNode = resolveEditableNode(root, targetLabel, ownedNodes)
                ?: return if (targetLabel != null) {
                    VoxUiActionResult.TargetNotFound(targetLabel)
                } else {
                    VoxUiActionResult.Failed("No focused or editable text field found on screen.")
                }

            if (editableNode.isPassword) {
                return VoxUiActionResult.ProtectedSurface(
                    "Refused to type into a password field for security."
                )
            }

            val finalText = if (append) {
                val existing = editableNode.text?.toString().orEmpty()
                if (existing.isEmpty()) text else "$existing $text"
            } else {
                text
            }

            val args = Bundle().apply {
                putCharSequence(
                    AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE,
                    finalText
                )
            }
            val ok = editableNode.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
            return if (ok) {
                VoxUiActionResult.Succeeded(
                    summary = if (append) "Appended text" else "Entered text",
                    matchedLabel = targetLabel ?: "text field",
                    foregroundPackage = root.packageName?.toString()
                )
            } else {
                VoxUiActionResult.Failed("This text field did not accept text input.")
            }
        } finally {
            ownedNodes.forEach { recycleCompat(it) }
            recycleCompat(root)
        }
    }

    internal fun clearText(targetLabel: String?): VoxUiActionResult {
        if (isProtectedSurfaceActive()) {
            return VoxUiActionResult.ProtectedSurface("Screen is locked. Unlock manually before editing.")
        }
        val root = rootInActiveWindow
            ?: return VoxUiActionResult.Unavailable("Active window content is unavailable.")
        val ownedNodes = mutableListOf<AccessibilityNodeInfo>()
        try {
            val editableNode = resolveEditableNode(root, targetLabel, ownedNodes)
                ?: return VoxUiActionResult.Failed("No editable text field found to clear.")
            if (editableNode.isPassword) {
                return VoxUiActionResult.ProtectedSurface("Refused to modify a password field for security.")
            }
            val args = Bundle().apply {
                putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, "")
            }
            val ok = editableNode.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
            return if (ok) {
                VoxUiActionResult.Succeeded(
                    summary = "Cleared text field",
                    matchedLabel = targetLabel ?: "text field",
                    foregroundPackage = root.packageName?.toString()
                )
            } else {
                VoxUiActionResult.Failed("Could not clear the active text field.")
            }
        } finally {
            ownedNodes.forEach { recycleCompat(it) }
            recycleCompat(root)
        }
    }

    internal fun performTextAction(op: TextEditOp): VoxUiActionResult {
        if (isProtectedSurfaceActive()) {
            return VoxUiActionResult.ProtectedSurface("Screen is locked. Unlock manually before editing.")
        }
        val root = rootInActiveWindow
            ?: return VoxUiActionResult.Unavailable("Active window content is unavailable.")
        val ownedNodes = mutableListOf<AccessibilityNodeInfo>()
        try {
            val node = resolveEditableNode(root, targetLabel = null, ownedNodes = ownedNodes)
                ?: return VoxUiActionResult.Failed("No focused text field available.")
            if (node.isPassword && op != TextEditOp.SELECT_ALL) {
                return VoxUiActionResult.ProtectedSurface("Blocked clipboard action on a password field.")
            }
            val ok = when (op) {
                TextEditOp.SELECT_ALL -> {
                    val len = node.text?.length ?: 0
                    val args = Bundle().apply {
                        putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, 0)
                        putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, len)
                    }
                    node.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, args)
                }
                TextEditOp.COPY -> node.performAction(AccessibilityNodeInfo.ACTION_COPY)
                TextEditOp.PASTE -> node.performAction(AccessibilityNodeInfo.ACTION_PASTE)
                TextEditOp.CUT -> node.performAction(AccessibilityNodeInfo.ACTION_CUT)
            }
            val label = op.name.lowercase().replace('_', ' ')
            return if (ok) {
                VoxUiActionResult.Succeeded(
                    summary = "Performed $label",
                    foregroundPackage = root.packageName?.toString()
                )
            } else {
                VoxUiActionResult.Failed("Unable to perform $label on this field.")
            }
        } finally {
            ownedNodes.forEach { recycleCompat(it) }
            recycleCompat(root)
        }
    }

    internal fun scroll(direction: VoxScrollDirection): VoxUiActionResult {
        if (isProtectedSurfaceActive()) {
            return VoxUiActionResult.ProtectedSurface("Screen is locked. Unlock manually before scrolling.")
        }
        val root = rootInActiveWindow
            ?: return VoxUiActionResult.Unavailable("Active window content is unavailable.")
        val ownedNodes = mutableListOf<AccessibilityNodeInfo>()
        try {
            val scrollable = findBestScrollableNode(root, ownedNodes)
            if (scrollable != null) {
                val action = when (direction) {
                    VoxScrollDirection.DOWN, VoxScrollDirection.RIGHT, VoxScrollDirection.BOTTOM ->
                        AccessibilityNodeInfo.ACTION_SCROLL_FORWARD
                    VoxScrollDirection.UP, VoxScrollDirection.LEFT, VoxScrollDirection.TOP ->
                        AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD
                }
                val iterations = if (direction == VoxScrollDirection.TOP || direction == VoxScrollDirection.BOTTOM) 4 else 1
                var anySucceeded = false
                for (i in 0 until iterations) {
                    if (scrollable.performAction(action)) {
                        anySucceeded = true
                    } else {
                        break
                    }
                }
                if (anySucceeded) {
                    return VoxUiActionResult.Succeeded(
                        summary = "Scrolled ${direction.name.lowercase()}",
                        foregroundPackage = root.packageName?.toString()
                    )
                }
            }
        } finally {
            ownedNodes.forEach { recycleCompat(it) }
            recycleCompat(root)
        }
        // Fallback to gesture swipe when no scrollable node responds to scroll actions.
        return dispatchDirectionalSwipe(direction)
    }

    internal fun dispatchDirectionalSwipe(direction: VoxScrollDirection): VoxUiActionResult {
        if (isProtectedSurfaceActive()) {
            return VoxUiActionResult.ProtectedSurface("Screen is locked. Unlock manually before swiping.")
        }
        val metrics = readScreenMetrics()
        val width = metrics.widthPixels.toFloat().coerceAtLeast(320f)
        val height = metrics.heightPixels.toFloat().coerceAtLeast(480f)
        val cx = width * 0.5f
        val cy = height * 0.5f

        val (startX, startY, endX, endY) = when (direction) {
            VoxScrollDirection.DOWN, VoxScrollDirection.BOTTOM -> Quad(cx, height * 0.74f, cx, height * 0.28f)
            VoxScrollDirection.UP, VoxScrollDirection.TOP -> Quad(cx, height * 0.28f, cx, height * 0.74f)
            VoxScrollDirection.LEFT -> Quad(width * 0.80f, cy, width * 0.20f, cy)
            VoxScrollDirection.RIGHT -> Quad(width * 0.20f, cy, width * 0.80f, cy)
        }

        val path = Path().apply {
            moveTo(startX, startY)
            lineTo(endX, endY)
        }
        val stroke = GestureDescription.StrokeDescription(path, 0L, 280L)
        val gesture = GestureDescription.Builder().addStroke(stroke).build()

        val latch = CountDownLatch(1)
        val completed = AtomicBoolean(false)
        val dispatched = dispatchGesture(
            gesture,
            object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) {
                    completed.set(true)
                    latch.countDown()
                }

                override fun onCancelled(gestureDescription: GestureDescription?) {
                    completed.set(false)
                    latch.countDown()
                }
            },
            null
        )
        if (!dispatched) {
            return VoxUiActionResult.Failed("Android could not dispatch swipe gesture.")
        }
        latch.await(1_000L, TimeUnit.MILLISECONDS)
        return if (completed.get()) {
            VoxUiActionResult.Succeeded(
                summary = "Swiped ${direction.name.lowercase()}",
                foregroundPackage = foregroundPackage
            )
        } else {
            VoxUiActionResult.Failed("Swipe gesture was cancelled or interrupted.")
        }
    }

    internal fun summarizeVisibleScreen(): VoxUiActionResult {
        if (isProtectedSurfaceActive()) {
            return VoxUiActionResult.ProtectedSurface("Screen is locked; content cannot be read.")
        }
        val root = rootInActiveWindow
            ?: return VoxUiActionResult.Unavailable("Active window content is unavailable.")
        val ownedNodes = mutableListOf<AccessibilityNodeInfo>()
        try {
            val labels = mutableListOf<String>()
            val queue = ArrayDeque<Pair<AccessibilityNodeInfo, Int>>()
            queue.add(root to 0)
            var visited = 0
            while (queue.isNotEmpty() && visited < MAX_VISITED_NODES && labels.size < 16) {
                val (node, depth) = queue.removeFirst()
                visited++
                if (!node.isPassword) {
                    val label = extractDisplayLabel(node)
                    if (!label.isNullOrBlank() && label.length <= 60 && label !in labels) {
                        labels.add(label)
                    }
                }
                if (depth < MAX_TREE_DEPTH) {
                    for (i in 0 until node.childCount) {
                        val child = node.getChild(i) ?: continue
                        ownedNodes.add(child)
                        queue.add(child to (depth + 1))
                    }
                }
            }
            val pkg = root.packageName?.toString()
            return if (labels.isEmpty()) {
                VoxUiActionResult.Succeeded(
                    summary = "No readable text controls visible in current window.",
                    foregroundPackage = pkg
                )
            } else {
                VoxUiActionResult.Succeeded(
                    summary = "Visible items: ${labels.take(8).joinToString(", ")}",
                    foregroundPackage = pkg
                )
            }
        } finally {
            ownedNodes.forEach { recycleCompat(it) }
            recycleCompat(root)
        }
    }

    private fun resolveEditableNode(
        root: AccessibilityNodeInfo,
        targetLabel: String?,
        ownedNodes: MutableList<AccessibilityNodeInfo>
    ): AccessibilityNodeInfo? {
        if (!targetLabel.isNullOrBlank()) {
            val matches = findMatchingNodes(root, targetLabel, ownedNodes)
            return matches.firstOrNull { it.node.isEditable }?.node
        }
        val focused = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
        if (focused != null) {
            ownedNodes.add(focused)
            if (focused.isEditable) return focused
        }
        val queue = ArrayDeque<Pair<AccessibilityNodeInfo, Int>>()
        queue.add(root to 0)
        var visited = 0
        while (queue.isNotEmpty() && visited < MAX_VISITED_NODES) {
            val (node, depth) = queue.removeFirst()
            visited++
            if (node.isEditable && node.isVisibleToUser) {
                return node
            }
            if (depth < MAX_TREE_DEPTH) {
                for (i in 0 until node.childCount) {
                    val child = node.getChild(i) ?: continue
                    ownedNodes.add(child)
                    queue.add(child to (depth + 1))
                }
            }
        }
        return null
    }

    private fun findBestScrollableNode(
        root: AccessibilityNodeInfo,
        ownedNodes: MutableList<AccessibilityNodeInfo>
    ): AccessibilityNodeInfo? {
        val queue = ArrayDeque<Pair<AccessibilityNodeInfo, Int>>()
        queue.add(root to 0)
        var visited = 0
        while (queue.isNotEmpty() && visited < MAX_VISITED_NODES) {
            val (node, depth) = queue.removeFirst()
            visited++
            if (node.isScrollable && node.isVisibleToUser) {
                return node
            }
            if (depth < MAX_TREE_DEPTH) {
                for (i in 0 until node.childCount) {
                    val child = node.getChild(i) ?: continue
                    ownedNodes.add(child)
                    queue.add(child to (depth + 1))
                }
            }
        }
        return null
    }

    private fun findActionableAncestor(
        start: AccessibilityNodeInfo,
        longClick: Boolean,
        ownedNodes: MutableList<AccessibilityNodeInfo>
    ): AccessibilityNodeInfo? {
        var current: AccessibilityNodeInfo? = start
        var hops = 0
        while (current != null && hops < 5) {
            val supported = if (longClick) current.isLongClickable else current.isClickable
            if (supported) return current
            val parent = current.parent
            if (parent != null) {
                ownedNodes.add(parent)
            }
            current = parent
            hops++
        }
        return null
    }

    private fun findMatchingNodes(
        root: AccessibilityNodeInfo,
        targetLabel: String,
        ownedNodes: MutableList<AccessibilityNodeInfo>
    ): List<ScoredNode> {
        val query = VoxLanguageNormalizer.normalizeForMatching(targetLabel)
        if (query.isEmpty()) return emptyList()
        val queryTokens = query.split(' ').filter { it.length >= 2 }.toSet()

        val scored = mutableListOf<ScoredNode>()
        val queue = ArrayDeque<Pair<AccessibilityNodeInfo, Int>>()
        queue.add(root to 0)
        var visited = 0
        while (queue.isNotEmpty() && visited < MAX_VISITED_NODES) {
            val (node, depth) = queue.removeFirst()
            visited++
            if (node.isVisibleToUser && !node.isPassword) {
                val label = extractDisplayLabel(node)
                if (!label.isNullOrBlank()) {
                    val score = computeMatchScore(label, query, queryTokens, node)
                    if (score >= MIN_MATCH_SCORE) {
                        scored.add(ScoredNode(node, label, score))
                    }
                }
            }
            if (depth < MAX_TREE_DEPTH) {
                for (i in 0 until node.childCount) {
                    val child = node.getChild(i) ?: continue
                    ownedNodes.add(child)
                    queue.add(child to (depth + 1))
                }
            }
        }
        return scored.sortedByDescending { it.score }
    }

    private fun computeMatchScore(
        rawLabel: String,
        query: String,
        queryTokens: Set<String>,
        node: AccessibilityNodeInfo
    ): Int {
        val label = VoxLanguageNormalizer.normalizeForMatching(rawLabel)
        if (label.isEmpty()) return 0
        var score = when {
            label == query -> 100
            label.startsWith(query) -> 84
            label.contains(query) -> 72
            queryTokens.isNotEmpty() -> {
                val labelTokens = label.split(' ').filter { it.isNotEmpty() }.toSet()
                val overlap = queryTokens.count { it in labelTokens }
                if (overlap > 0) (overlap * 60) / queryTokens.size else 0
            }
            else -> 0
        }
        if (score > 0 && (node.isClickable || node.isEditable)) {
            score += 8
        }
        return score
    }

    private fun extractDisplayLabel(node: AccessibilityNodeInfo): String? {
        if (node.isPassword) return null
        val text = node.text?.toString()?.trim()
        if (!text.isNullOrEmpty()) return text
        val desc = node.contentDescription?.toString()?.trim()
        if (!desc.isNullOrEmpty()) return desc
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val hint = node.hintText?.toString()?.trim()
            if (!hint.isNullOrEmpty()) return hint
        }
        return null
    }

    private fun readScreenMetrics(): DisplayMetrics {
        val metrics = DisplayMetrics()
        val wm = getSystemService(WindowManager::class.java)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && wm != null) {
            val bounds = wm.currentWindowMetrics.bounds
            metrics.widthPixels = bounds.width()
            metrics.heightPixels = bounds.height()
        } else {
            @Suppress("DEPRECATION")
            wm?.defaultDisplay?.getMetrics(metrics)
        }
        return metrics
    }

    private fun recycleCompat(node: AccessibilityNodeInfo?) {
        if (node == null) return
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
            try {
                @Suppress("DEPRECATION")
                node.recycle()
            } catch (_: Exception) {
                // Ignore already-recycled node.
            }
        }
    }

    private data class ScoredNode(
        val node: AccessibilityNodeInfo,
        val displayLabel: String,
        val score: Int
    )

    private data class Quad(
        val x1: Float,
        val y1: Float,
        val x2: Float,
        val y2: Float
    )

    companion object {
        private const val MAX_TREE_DEPTH = 18
        private const val MAX_VISITED_NODES = 350
        private const val MIN_MATCH_SCORE = 55
        private const val AMBIGUITY_SCORE_MARGIN = 6
    }
}
