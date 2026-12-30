package com.vox.assistant.ol.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

class VoxDatabase private constructor(context: Context) : SQLiteOpenHelper(
    context.applicationContext,
    DATABASE_NAME,
    null,
    DATABASE_VERSION
), CommandLogDao {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS $TABLE_LOGS (
                $COL_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                $COL_SPOKEN_PHRASE TEXT NOT NULL,
                $COL_ACTION_TITLE TEXT NOT NULL,
                $COL_RESULT_DETAIL TEXT NOT NULL,
                $COL_DISTANCE_NOTE TEXT NOT NULL,
                $COL_SUCCEEDED INTEGER NOT NULL,
                $COL_TIMESTAMP INTEGER NOT NULL
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        db.execSQL("DROP TABLE IF EXISTS $TABLE_LOGS")
        onCreate(db)
    }

    fun commandLogDao(): CommandLogDao = this

    @Synchronized
    override fun getRecentLogs(): List<CommandLogEntity> {
        val db = readableDatabase
        val logs = ArrayList<CommandLogEntity>()
        db.query(
            TABLE_LOGS,
            arrayOf(
                COL_ID,
                COL_SPOKEN_PHRASE,
                COL_ACTION_TITLE,
                COL_RESULT_DETAIL,
                COL_DISTANCE_NOTE,
                COL_SUCCEEDED,
                COL_TIMESTAMP
            ),
            null,
            null,
            null,
            null,
            "$COL_TIMESTAMP DESC, $COL_ID DESC",
            "50"
        ).use { cursor ->
            val idxId = cursor.getColumnIndexOrThrow(COL_ID)
            val idxPhrase = cursor.getColumnIndexOrThrow(COL_SPOKEN_PHRASE)
            val idxTitle = cursor.getColumnIndexOrThrow(COL_ACTION_TITLE)
            val idxDetail = cursor.getColumnIndexOrThrow(COL_RESULT_DETAIL)
            val idxDistance = cursor.getColumnIndexOrThrow(COL_DISTANCE_NOTE)
            val idxSucceeded = cursor.getColumnIndexOrThrow(COL_SUCCEEDED)
            val idxTimestamp = cursor.getColumnIndexOrThrow(COL_TIMESTAMP)

            while (cursor.moveToNext()) {
                logs.add(
                    CommandLogEntity(
                        id = cursor.getLong(idxId),
                        spokenPhrase = cursor.getString(idxPhrase),
                        actionTitle = cursor.getString(idxTitle),
                        resultDetail = cursor.getString(idxDetail),
                        distanceNote = cursor.getString(idxDistance),
                        succeeded = cursor.getInt(idxSucceeded) != 0,
                        timestampMillis = cursor.getLong(idxTimestamp)
                    )
                )
            }
        }
        return logs
    }

    @Synchronized
    override fun insertLog(entry: CommandLogEntity): Long {
        val values = ContentValues().apply {
            put(COL_SPOKEN_PHRASE, entry.spokenPhrase)
            put(COL_ACTION_TITLE, entry.actionTitle)
            put(COL_RESULT_DETAIL, entry.resultDetail)
            put(COL_DISTANCE_NOTE, entry.distanceNote)
            put(COL_SUCCEEDED, if (entry.succeeded) 1 else 0)
            put(COL_TIMESTAMP, entry.timestampMillis)
        }
        return writableDatabase.insert(TABLE_LOGS, null, values)
    }

    @Synchronized
    override fun clearAll() {
        writableDatabase.delete(TABLE_LOGS, null, null)
    }

    companion object {
        private const val DATABASE_NAME = "vox_command_offline.db"
        private const val DATABASE_VERSION = 1
        private const val TABLE_LOGS = "command_logs"

        private const val COL_ID = "id"
        private const val COL_SPOKEN_PHRASE = "spokenPhrase"
        private const val COL_ACTION_TITLE = "actionTitle"
        private const val COL_RESULT_DETAIL = "resultDetail"
        private const val COL_DISTANCE_NOTE = "distanceNote"
        private const val COL_SUCCEEDED = "succeeded"
        private const val COL_TIMESTAMP = "timestampMillis"

        @Volatile
        private var instance: VoxDatabase? = null

        fun getInstance(context: Context): VoxDatabase {
            return instance ?: synchronized(this) {
                instance ?: VoxDatabase(context).also { instance = it }
            }
        }
    }
}
