package com.vox.assistant.ol.accessibility

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.provider.Settings
import com.vox.assistant.ol.command.VoxGlobalNavigation
import com.vox.assistant.ol.command.VoxScrollDirection
import java.lang.ref.WeakReference
import java.util.concurrent.atomic.AtomicReference

/**
 * Immutable result contract for general Android Accessibility UI operations.
 */
sealed interface VoxUiActionResult {
    data class Succeeded(
        val summary: String,
        val matchedLabel: String? = null,
        val foregroundPackage: String? = null
    ) : VoxUiActionResult

    data class Unavailable(val reason: String) : VoxUiActionResult
    data class TargetNotFound(val target: String) : VoxUiActionResult
    data class AmbiguousTarget(
        val target: String,
        val candidates: List<String>
    ) : VoxUiActionResult

    data class ProtectedSurface(val reason: String) : VoxUiActionResult
    data class Failed(val reason: String) : VoxUiActionResult
}

/**
 * Redacted summary of a visible UI element. Never contains password field text.
 */
data class VoxUiNodeSummary(
    val label: String,
    val isClickable: Boolean,
    val isEditable: Boolean,
    val isScrollable: Boolean
)

data class VoxAccessibilityStatus(
    val enabledInSettings: Boolean,
    val serviceConnected: Boolean,
    val foregroundPackage: String?,
    val protectedSurfaceActive: Boolean
) {
    val isOperational: Boolean
        get() = enabledInSettings && serviceConnected && !protectedSurfaceActive
}

/**
 * Process-level bridge between OL action execution and the user-enabled
 * [VoxAccessibilityService]. Never exposes raw [android.view.accessibility.AccessibilityNodeInfo]
 * instances outside the service lifecycle.
 */
object VoxAccessibilityBridge {

    private val activeServiceRef = AtomicReference<WeakReference<VoxAccessibilityService>?>(null)

    @Volatile
    private var lastForegroundPackage: String? = null

    @Volatile
    private var onForegroundAppChanged: ((String?) -> Unit)? = null

    fun attachService(service: VoxAccessibilityService) {
        activeServiceRef.set(WeakReference(service))
    }

    fun detachService(service: VoxAccessibilityService) {
        val current = activeServiceRef.get()?.get()
        if (current == null || current === service) {
            activeServiceRef.set(null)
            lastForegroundPackage = null
        }
    }

    fun setForegroundAppListener(listener: ((String?) -> Unit)?) {
        onForegroundAppChanged = listener
    }

    internal fun notifyForegroundPackage(packageName: String?) {
        if (packageName != lastForegroundPackage) {
            lastForegroundPackage = packageName
            onForegroundAppChanged?.invoke(packageName)
        }
    }

    fun currentForegroundPackage(): String? = lastForegroundPackage

    fun isServiceConnected(): Boolean = activeServiceRef.get()?.get() != null

    fun isEnabledInSettings(context: Context): Boolean {
        return try {
            val enabled = Settings.Secure.getString(
                context.contentResolver,
                Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES
            ) ?: return false
            val expectedFull = ComponentName(
                context.packageName,
                VoxAccessibilityService::class.java.name
            ).flattenToString()
            val expectedShort = ComponentName(
                context.packageName,
                VoxAccessibilityService::class.java.name
            ).flattenToShortString()
            enabled.split(':').any { entry ->
                val trimmed = entry.trim()
                trimmed.equals(expectedFull, ignoreCase = true) ||
                    trimmed.equals(expectedShort, ignoreCase = true)
            }
        } catch (_: Exception) {
            false
        }
    }

    fun inspectStatus(context: Context): VoxAccessibilityStatus {
        val service = activeServiceRef.get()?.get()
        val enabled = isEnabledInSettings(context)
        val protected = service?.isProtectedSurfaceActive() ?: false
        return VoxAccessibilityStatus(
            enabledInSettings = enabled,
            serviceConnected = service != null,
            foregroundPackage = service?.currentForegroundPackage() ?: lastForegroundPackage,
            protectedSurfaceActive = protected
        )
    }

    fun openAccessibilitySettings(context: Context): Boolean {
        val intent = Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            context.startActivity(intent)
            true
        } catch (_: Exception) {
            false
        }
    }

    fun performGlobalNavigation(navigation: VoxGlobalNavigation): VoxUiActionResult =
        requireService { it.executeGlobalNavigation(navigation) }

    fun clickTarget(targetLabel: String, longClick: Boolean = false): VoxUiActionResult =
        requireService { it.clickByLabel(targetLabel, longClick = longClick) }

    fun focusTarget(targetLabel: String): VoxUiActionResult =
        requireService { it.focusByLabel(targetLabel) }

    fun setText(text: String, targetLabel: String? = null, append: Boolean = false): VoxUiActionResult =
        requireService { it.inputText(text, targetLabel = targetLabel, append = append) }

    fun clearText(targetLabel: String? = null): VoxUiActionResult =
        requireService { it.clearText(targetLabel = targetLabel) }

    fun selectAll(): VoxUiActionResult =
        requireService { it.performTextAction(TextEditOp.SELECT_ALL) }

    fun copy(): VoxUiActionResult =
        requireService { it.performTextAction(TextEditOp.COPY) }

    fun paste(): VoxUiActionResult =
        requireService { it.performTextAction(TextEditOp.PASTE) }

    fun cut(): VoxUiActionResult =
        requireService { it.performTextAction(TextEditOp.CUT) }

    fun scroll(direction: VoxScrollDirection): VoxUiActionResult =
        requireService { it.scroll(direction) }

    fun swipe(direction: VoxScrollDirection): VoxUiActionResult =
        requireService { it.dispatchDirectionalSwipe(direction) }

    fun summarizeScreen(): VoxUiActionResult =
        requireService { it.summarizeVisibleScreen() }

    private fun requireService(block: (VoxAccessibilityService) -> VoxUiActionResult): VoxUiActionResult {
        val service = activeServiceRef.get()?.get()
            ?: return VoxUiActionResult.Unavailable(
                "Vox Accessibility Control is disabled. Enable it in Android Accessibility settings."
            )
        return try {
            block(service)
        } catch (_: SecurityException) {
            VoxUiActionResult.ProtectedSurface("Android blocked access to this protected surface.")
        } catch (t: Throwable) {
            VoxUiActionResult.Failed(t.localizedMessage ?: "Accessibility action failed.")
        }
    }
}

internal enum class TextEditOp {
    SELECT_ALL,
    COPY,
    PASTE,
    CUT
}
