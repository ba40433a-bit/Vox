package com.vox.assistant.ol.service

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import com.vox.assistant.ol.auth.AuthorizationToken
import com.vox.assistant.ol.auth.CommandSensitivity
import com.vox.assistant.ol.auth.VoxAuthorizationGateRegistry
import com.vox.assistant.ol.command.VoxActionType
import com.vox.assistant.ol.command.VoxCommandContextSnapshot
import com.vox.assistant.ol.command.VoxCommandParser
import com.vox.assistant.ol.command.VoxContextResolver
import com.vox.assistant.ol.command.VoxLanguageMode
import com.vox.assistant.ol.command.VoxParsedCommand

data class CommandExecutionResult(
    val title: String,
    val subtitle: String,
    val spokenReply: String,
    val succeeded: Boolean
)

object CommandExecutor {

    /**
     * Direct legacy entry point is strictly gated through [VoxAuthorizationGate].
     * Calling without verified voice audio fails closed and never runs any action.
     */
    fun execute(
        context: Context,
        rawPhrase: String,
        pcm16: ShortArray? = null,
        sampleRateHz: Int = 16000,
        challengeId: String? = null,
        spokenChallengePhrase: String? = null,
        additionalConfirmationGranted: Boolean = false
    ): CommandExecutionResult {
        val gate = VoxAuthorizationGateRegistry.get(context)
        return gate.authorizeAndExecute(
            context = context,
            rawPhrase = rawPhrase,
            pcm16 = pcm16,
            sampleRateHz = sampleRateHz,
            challengeId = challengeId,
            spokenChallengePhrase = spokenChallengePhrase,
            additionalConfirmationGranted = additionalConfirmationGranted,
            executor = ::executeWithToken
        )
    }

    /**
     * Executes a command ONLY if [token] is valid, unexpired, bound to [rawPhrase],
     * and atomically consumed from [VoxAuthorizationGateRegistry].
     */
    fun executeWithToken(
        context: Context,
        rawPhrase: String,
        token: AuthorizationToken?
    ): CommandExecutionResult = executeWithToken(
        context = context,
        rawPhrase = rawPhrase,
        token = token,
        contextResolver = null,
        languageMode = VoxLanguageMode.BILINGUAL_UR_EN
    )

    fun executeWithToken(
        context: Context,
        rawPhrase: String,
        token: AuthorizationToken?,
        contextResolver: VoxContextResolver?,
        languageMode: VoxLanguageMode = VoxLanguageMode.BILINGUAL_UR_EN,
        stepExecutor: (Context, VoxParsedCommand, VoxContextResolver?, Boolean) -> CommandExecutionResult =
            VoxActionExecutor::execute
    ): CommandExecutionResult {
        val snapshot = contextResolver?.snapshot() ?: VoxCommandContextSnapshot()
        val gate = VoxAuthorizationGateRegistry.get(context)
        if (!gate.consumeToken(token, rawPhrase, snapshot)) {
            return CommandExecutionResult(
                title = "Authorization Required",
                subtitle = "Command blocked: valid single-use voice authorization token missing.",
                spokenReply = "Command blocked because authorization failed",
                succeeded = false
            )
        }
        val verifiedToken = token!!
        if (verifiedToken.sensitivity == CommandSensitivity.SENSITIVE &&
            !verifiedToken.additionalConfirmationVerified
        ) {
            return CommandExecutionResult(
                title = "Confirmation Required",
                subtitle = "This sensitive command requires additional device confirmation.",
                spokenReply = "Please confirm this action on your device first",
                succeeded = false
            )
        }
        return executeAuthorizedInternal(
            context = context,
            rawPhrase = rawPhrase,
            snapshot = snapshot,
            contextResolver = contextResolver,
            languageMode = languageMode,
            additionalConfirmationVerified = verifiedToken.additionalConfirmationVerified,
            stepExecutor = stepExecutor
        )
    }

    private fun executeAuthorizedInternal(
        context: Context,
        rawPhrase: String,
        snapshot: VoxCommandContextSnapshot,
        contextResolver: VoxContextResolver?,
        languageMode: VoxLanguageMode,
        additionalConfirmationVerified: Boolean,
        stepExecutor: (Context, VoxParsedCommand, VoxContextResolver?, Boolean) -> CommandExecutionResult
    ): CommandExecutionResult {
        val sequence = VoxCommandParser.parseSequence(
            rawText = rawPhrase,
            context = snapshot,
            languageMode = languageMode
        )

        if (sequence.isEmpty() || (sequence.size > 1 && sequence.any { it.actionType == VoxActionType.UNKNOWN })) {
            return CommandExecutionResult(
                title = "Command Not Matched",
                subtitle = "Ambiguous or unrecognized multi-step command was blocked safely.",
                spokenReply = "Sorry, I didn't recognize part of that command",
                succeeded = false
            )
        }

        // Fail closed before running ANY step (single or compound) if ANY action requires confirmation.
        if (sequence.any { it.requiresExplicitConfirmation } && !additionalConfirmationVerified) {
            return CommandExecutionResult(
                title = "Confirmation Required",
                subtitle = "Confirmation required for: ${VoxCommandParser.describeSequenceForConfirmation(rawPhrase, snapshot, languageMode)}",
                spokenReply = "Please confirm this action on your device first",
                succeeded = false
            )
        }

        vibrateBriefly(context)

        if (sequence.size == 1) {
            return stepExecutor(
                context,
                sequence.first(),
                contextResolver,
                additionalConfirmationVerified
            )
        }

        val completedSummaries = mutableListOf<String>()
        for ((index, parsedStep) in sequence.withIndex()) {
            val stepResult = stepExecutor(
                context,
                parsedStep,
                contextResolver,
                additionalConfirmationVerified
            )
            if (!stepResult.succeeded) {
                val progressNote = if (completedSummaries.isNotEmpty()) {
                    "Completed ${completedSummaries.size}/${sequence.size} (${completedSummaries.joinToString("; ")}). "
                } else {
                    ""
                }
                return CommandExecutionResult(
                    title = "Step ${index + 1}/${sequence.size}: ${stepResult.title}",
                    subtitle = "${progressNote}Stopped: ${stepResult.subtitle}",
                    spokenReply = stepResult.spokenReply,
                    succeeded = false
                )
            }
            completedSummaries += stepResult.subtitle
        }

        return CommandExecutionResult(
            title = "Completed ${sequence.size} Actions",
            subtitle = completedSummaries.joinToString(" • "),
            spokenReply = "Completed ${sequence.size} actions",
            succeeded = true
        )
    }

    private fun vibrateBriefly(context: Context) {
        try {
            val vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                context.getSystemService(VibratorManager::class.java)?.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                context.getSystemService(Vibrator::class.java)
            }
            if (vibrator?.hasVibrator() == true) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    vibrator.vibrate(VibrationEffect.createOneShot(45L, VibrationEffect.DEFAULT_AMPLITUDE))
                } else {
                    @Suppress("DEPRECATION")
                    vibrator.vibrate(45L)
                }
            }
        } catch (_: Exception) {
            // Safely ignore missing vibrator hardware or permission edge cases
        }
    }
}
