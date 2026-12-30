package com.vox.assistant.ol.data

import android.content.Context
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class VoxRepository(context: Context) {
    private val dao: CommandLogDao = VoxDatabase.getInstance(context).commandLogDao()
    val settingsStore: VoxSettingsStore = VoxSettingsStore.getInstance(context)

    private val ioExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "VoxRepositoryIO").apply { isDaemon = true }
    }

    private val _recentLogs = MutableVoxState<List<CommandLogEntity>>(emptyList())
    val recentLogs: VoxState<List<CommandLogEntity>> = _recentLogs.asVoxState()
    val preferences: VoxState<VoxPreferences> = settingsStore.preferences

    init {
        ioExecutor.execute {
            try {
                _recentLogs.value = dao.getRecentLogs()
            } catch (_: Exception) {
                // Unit test environments or restricted contexts remain safe
            }
        }
    }

    fun logCommand(
        spokenPhrase: String,
        actionTitle: String,
        resultDetail: String,
        distanceNote: String,
        succeeded: Boolean
    ) {
        ioExecutor.execute {
            try {
                dao.insertLog(
                    CommandLogEntity(
                        spokenPhrase = spokenPhrase,
                        actionTitle = actionTitle,
                        resultDetail = resultDetail,
                        distanceNote = distanceNote,
                        succeeded = succeeded
                    )
                )
                _recentLogs.value = dao.getRecentLogs()
            } catch (_: Exception) {
                // Non-fatal if storage is unavailable
            }
        }
    }

    fun clearLogs() {
        ioExecutor.execute {
            try {
                dao.clearAll()
                _recentLogs.value = emptyList()
            } catch (_: Exception) {
            }
        }
    }
}
