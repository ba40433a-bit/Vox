package com.vox.assistant.ol.command

import java.security.SecureRandom

/**
 * Thread-safe, ephemeral session context and expiring single-use pending
 * confirmation store for continuous voice command sessions.
 *
 * Wiped completely on session termination, timeout, error, or service shutdown.
 */
class VoxContextResolver(
    private val confirmationTtlMs: Long = DEFAULT_CONFIRMATION_TTL_MS,
    private val clockMs: () -> Long = { System.currentTimeMillis() }
) {
    private val lock = Any()
    private val random = SecureRandom()

    private var activeForegroundPackage: String? = null
    private var activeForegroundAppLabel: String? = null
    private var lastTargetLabel: String? = null
    private var lastScrollDirection: VoxScrollDirection? = null
    private var lastCommand: VoxParsedCommand? = null
    private var pendingConfirmation: VoxPendingConfirmation? = null

    fun snapshot(): VoxCommandContextSnapshot = synchronized(lock) {
        pruneExpiredConfirmationLocked()
        VoxCommandContextSnapshot(
            activeForegroundPackage = activeForegroundPackage,
            activeForegroundAppLabel = activeForegroundAppLabel,
            lastTargetLabel = lastTargetLabel,
            lastScrollDirection = lastScrollDirection,
            lastCommand = lastCommand,
            hasPendingConfirmation = pendingConfirmation != null,
            pendingConfirmationReason = pendingConfirmation?.reason
        )
    }

    fun updateForegroundApp(packageName: String?, appLabel: String? = null) = synchronized(lock) {
        if (packageName != activeForegroundPackage) {
            // Avoid leaking stale element labels from a previous app into a new app.
            lastTargetLabel = null
        }
        activeForegroundPackage = packageName
        activeForegroundAppLabel = appLabel
    }

    fun recordExecutedCommand(command: VoxParsedCommand) = synchronized(lock) {
        if (command.actionType == VoxActionType.SESSION_STOP ||
            command.actionType == VoxActionType.CANCEL_PENDING ||
            command.actionType == VoxActionType.CONFIRM_PENDING ||
            command.actionType == VoxActionType.UNKNOWN
        ) {
            return@synchronized
        }
        lastCommand = command
        if (!command.targetLabel.isNullOrBlank()) {
            lastTargetLabel = command.targetLabel
        }
        if (command.scrollDirection != null) {
            lastScrollDirection = command.scrollDirection
        }
    }

    fun stagePendingConfirmation(command: VoxParsedCommand, reason: String): VoxPendingConfirmation =
        synchronized(lock) {
            val nonceBytes = ByteArray(12)
            random.nextBytes(nonceBytes)
            val nonce = nonceBytes.joinToString("") { "%02x".format(it) }
            val staged = VoxPendingConfirmation(
                nonce = nonce,
                command = command,
                expiresAtMs = clockMs() + confirmationTtlMs,
                reason = reason
            )
            pendingConfirmation = staged
            staged
        }

    fun consumePendingConfirmation(): VoxPendingConfirmation? = synchronized(lock) {
        pruneExpiredConfirmationLocked()
        val staged = pendingConfirmation
        pendingConfirmation = null
        staged
    }

    fun clearPendingConfirmation() = synchronized(lock) {
        pendingConfirmation = null
    }

    fun clear() = synchronized(lock) {
        activeForegroundPackage = null
        activeForegroundAppLabel = null
        lastTargetLabel = null
        lastScrollDirection = null
        lastCommand = null
        pendingConfirmation = null
    }

    private fun pruneExpiredConfirmationLocked() {
        val current = pendingConfirmation ?: return
        if (clockMs() > current.expiresAtMs) {
            pendingConfirmation = null
        }
    }

    companion object {
        const val DEFAULT_CONFIRMATION_TTL_MS: Long = 20_000L
    }
}
