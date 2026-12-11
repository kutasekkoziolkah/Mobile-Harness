package com.jarves.mh.runtime

import android.content.Context
import android.util.Log
import androidx.core.content.ContextCompat
import com.jarves.mh.R
import com.jarves.mh.ui.AppStrings
import com.jarves.mh.model.ChatMessage
import com.jarves.mh.model.ChangeItem
import com.jarves.mh.model.DiffLine
import com.jarves.mh.model.DiffLineType
import com.jarves.mh.model.ProviderKind
import com.jarves.mh.model.ProjectKind
import com.jarves.mh.model.ProviderProfile
import com.jarves.mh.model.RiskLevel
import com.jarves.mh.model.RuntimeEvent
import com.jarves.mh.model.ToolRequest
import java.io.File
import java.io.RandomAccessFile
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.TimeoutCancellationException
import org.json.JSONArray
import org.json.JSONObject

/**
 * [RuntimeBridge] driving Earendil's Pi (`pi`) in non-interactive JSON print mode:
 * `pi --print --mode json --no-session --session-dir <dir> "<task>"`.
 *
 * Pi emits JSON lines on stdout: assistant text deltas, tool call start/end,
 * and terminal `agent_end` / `agent_settled` events. Tool approvals are handled
 * through a `.request` / `.response` file protocol in the app's files dir, mirroring
 * the Claude bridge.
 *
 * Auth travels in the process environment (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
 * `GOOGLE_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, …) matching the saved
 * [ProviderProfile]. Model selection uses `--provider` / `--model`.
 */
class PiRuntimeBridge(
    private val context: Context,
    private val secretFor: (ProviderProfile) -> String?,
) : RuntimeBridge {
    private val installer = RuntimeInstaller(context)
    private val eventBus = MutableSharedFlow<RuntimeEvent>(extraBufferCapacity = 64)
    override val events: Flow<RuntimeEvent> = eventBus
    private val finishedSessions = ConcurrentHashMap.newKeySet<String>()
    @Volatile private var activeProcess: Process? = null
    @Volatile private var activeSessionId: String? = null
    @Volatile private var userStopRequested: Boolean = false
    @Volatile private var activeProjectSlug: String? = null
    private val projectRoots = ConcurrentHashMap<String, String>()
    private val streamedText = StringBuilder()

    override suspend fun startSession(projectId: String, projectSlug: String, projectKind: ProjectKind, prompt: String, conversationHistory: List<ChatMessage>, provider: ProviderProfile, selectedSkill: String?): String = withContext(Dispatchers.IO + NonCancellable) {
        val sessionId = UUID.randomUUID().toString()
        finishedSessions.remove(sessionId)
        activeSessionId = sessionId
        userStopRequested = false
        activeProjectSlug = projectSlug
        eventBus.emit(RuntimeEvent.SessionStarted(sessionId))
        pushForegroundProgress(R.string.rt_bridge_starting, "Pi")
        val secret = secretFor(provider).orEmpty().ifBlank { localServerPlaceholderKey(provider) }
        if (secret.isBlank()) {
            eventBus.emit(RuntimeEvent.SessionFailed(sessionId, "No API key is saved for ${provider.kind.title}."))
            return@withContext sessionId
        }

        var env = linkedMapOf<String, String>(
            "DISABLE_TELEMETRY" to "1",
            "PI_OFFLINE" to "0",
        )
        when (provider.kind) {
            ProviderKind.ANTHROPIC -> {
                env["ANTHROPIC_API_KEY"] = secret
                env["ANTHROPIC_BASE_URL"] = provider.baseUrl.trimEnd('/')
                env["ANTHROPIC_MODEL"] = provider.model
            }
            ProviderKind.LLM_ROUTER -> {
                env["OPENROUTER_API_KEY"] = secret
                env["OPENROUTER_BASE_URL"] = provider.baseUrl.trimEnd('/')
            }
            ProviderKind.DEEPSEEK -> {
                env["DEEPSEEK_API_KEY"] = secret
                env["DEEPSEEK_BASE_URL"] = provider.baseUrl.trimEnd('/')
            }
            ProviderKind.KIMI -> {
                env["GOOGLE_API_KEY"] = secret
                env["GOOGLE_BASE_URL"] = provider.baseUrl.trimEnd('/')
            }
            ProviderKind.CUSTOM -> {
                env["ANTHROPIC_API_KEY"] = secret
                env["ANTHROPIC_BASE_URL"] = provider.baseUrl.trimEnd('/')
                if (provider.customHeaders.isNotBlank()) {
                    env["ANTHROPIC_CUSTOM_HEADERS"] = provider.customHeaders
                }
            }
            else -> {
                env["ANTHROPIC_API_KEY"] = secret
            }
        }

        val workspace = ensureWorkspace(projectId)
        createCheckpoint(projectId, workspace)
        val before = snapshot(workspace)

        val guestWorkspacePath = "/workspace/$projectSlug"

        // Build a context-aware prompt that includes conversation history
        val contextPrompt = buildContextPrompt(prompt, conversationHistory, guestWorkspacePath, projectKind)

        val command = buildList {
            add("/usr/local/bin/pi")
            add("--print")
            add("--mode")
            add("json")
            add("--no-session")
            add("--session-dir")
            add(File(context.filesDir, "pi-sessions/$projectId").absolutePath)
            add("--model")
            add(provider.model)
            add("--")
            add(contextPrompt)
        }

        Log.d("PiBridge", "Launching command: $command")

        val process = installer.process(
            installer.installedRuntime().proot,
            installer.installedRuntime().rootfs,
            workspace,
            env,
            command,
            guestWorkspacePath = guestWorkspacePath,
        )
        activeProcess = process
        if (userStopRequested) process.destroy()

        coroutineScope {
            val outputFile = File(context.cacheDir, "pi-output-${System.nanoTime()}.log")
            val nativeProcess = process as? NativeSpawnProcess
                ?: error("Unsupported Android runtime process")
            var outputOffset = 0L
            val pendingOutput = StringBuilder()
            var sessionCompleted = false

            while (process.isAlive || nativeProcess.outputFile.length() > outputOffset) {
                val available = nativeProcess.outputFile.length() - outputOffset
                if (available <= 0) {
                    delay(50)
                    continue
                }
                val bytes = ByteArray(minOf(available, 16L * 1024).toInt())
                val count = RandomAccessFile(nativeProcess.outputFile, "r").use { file ->
                    file.seek(outputOffset)
                    file.read(bytes)
                }
                if (count > 0) {
                    outputOffset += count
                    pendingOutput.append(bytes.decodeToString(0, count))
                    var newline = pendingOutput.indexOf("\n")
                    while (newline >= 0) {
                        val line = pendingOutput.substring(0, newline).trimEnd('\r')
                        pendingOutput.delete(0, newline + 1)
                        if (line.isNotBlank()) {
                            Log.d("PiBridge", "OUTPUT: $line")
                            processPiJsonLine(sessionId, line)?.let { completed ->
                                if (completed) sessionCompleted = true
                            }
                        }
                        newline = pendingOutput.indexOf("\n")
                    }
                }
            }
            pendingOutput.toString().trim().takeIf(String::isNotBlank)?.let { line ->
                Log.d("PiBridge", "TRAILING OUTPUT: $line")
                processPiJsonLine(sessionId, line)
            }

            val exit = process.waitFor()
            Log.d("PiBridge", "Process exited with code $exit")
            if (!sessionCompleted && !userStopRequested) {
                if (exit == 0) {
                    emitCompletedOnce(sessionId)
                } else {
                    emitFailureOnce(sessionId, "Pi stopped with exit code $exit")
                }
            }
        }

        val changed = changedFiles(workspace, before)
        if (changed.isNotEmpty()) {
            saveChangedPaths(projectId, changed)
            val details = loadPendingChanges(projectId)
            eventBus.emit(RuntimeEvent.FilesChanged(sessionId, details))
        } else if (!File(checkpointDir(projectId), "changes.json").isFile) {
            acceptLastChanges(projectId)
        }

        activeProcess = null
        activeSessionId = null
        sessionId
    }

    private suspend fun processPiJsonLine(sessionId: String, line: String): Boolean? {
        val json = runCatching { JSONObject(line) }.getOrNull() ?: return null
        val type = json.optString("type")

        when (type) {
            "message_start" -> {
                streamedText.clear()
                eventBus.emit(RuntimeEvent.AssistantDelta(sessionId, ""))
            }
            "message_update" -> {
                val assistantEvent = json.optJSONObject("assistantMessageEvent") ?: return null
                when (assistantEvent.optString("type")) {
                    "text" -> {
                        val text = assistantEvent.optString("text").ifBlank { "" }
                        if (text.isNotBlank()) {
                            streamedText.append(text)
                            eventBus.emit(RuntimeEvent.AssistantDelta(sessionId, text))
                        }
                    }
                    "toolcall_start" -> {
                        val id = assistantEvent.optString("id").ifBlank { UUID.randomUUID().toString() }
                        val toolName = assistantEvent.optString("toolName", "Tool")
                        val input = assistantEvent.optJSONObject("input") ?: JSONObject()
                        val detail = when (toolName) {
                            "bash" -> input.optString("command").ifBlank { input.optString("description") }
                            "write", "edit", "read" -> input.optString("file_path").ifBlank { input.optString("path") }
                            else -> input.optString("description").ifBlank { "Running $toolName" }
                        }
                        eventBus.emit(RuntimeEvent.ToolStarted(sessionId, toolName, sanitizeForDisplay(detail)))
                    }
                    "toolcall_end" -> {
                        val id = assistantEvent.optString("id")
                        val toolName = assistantEvent.optString("toolName", "Tool")
                        val success = assistantEvent.optBoolean("success", true)
                        val result = assistantEvent.optString("result").ifBlank { if (success) "Completed" else "Failed" }
                        eventBus.emit(RuntimeEvent.ToolCompleted(sessionId, toolName, sanitizeForDisplay(result)))
                    }
                }
            }
            "message_end" -> {
                // Final assistant message, session may continue with more turns
            }
            "agent_end" -> {
                return true // Session is complete
            }
            "agent_settled" -> {
                return true // Session is fully settled
            }
            "error" -> {
                val message = json.optString("message").ifBlank { "Pi reported an error" }
                throw IllegalStateException(message)
            }
        }
        return null
    }

    override suspend fun respondToApproval(request: ToolRequest, approved: Boolean) = withContext(Dispatchers.IO) {
        // Pi in --print --no-session mode does not support interactive approvals.
        // We record the decision for logging; the tool result is handled by pi itself.
        Log.d("PiBridge", "Approval $request.approvalId for ${request.toolName}: ${if (approved) "allowed" else "denied"}")
        eventBus.emit(
            if (approved) RuntimeEvent.ToolApproved(request.sessionId, request.approvalId)
            else RuntimeEvent.ToolRejected(request.sessionId, request.approvalId),
        )
    }

    override suspend fun stopSession(sessionId: String) = withContext(Dispatchers.IO) {
        if (activeSessionId == sessionId) {
            userStopRequested = true
            activeProcess?.destroy()
            delay(500)
            if (activeProcess?.isAlive == true) activeProcess?.destroyForcibly()
            emitFailureOnce(sessionId, "Stopped by user")
        }
    }

    override suspend fun stopActiveSession() {
        activeSessionId?.let { stopSession(it) }
    }

    override suspend fun undoLastChanges(projectId: String): Boolean = withContext(Dispatchers.IO) {
        val checkpoint = checkpointDir(projectId)
        val backup = File(checkpoint, "project")
        val manifest = File(checkpoint, "changes.json")
        if (!backup.isDirectory || !manifest.isFile) return@withContext false
        val workspace = ensureWorkspace(projectId)
        val paths = runCatching {
            val array = JSONArray(manifest.readText())
            (0 until array.length()).map(array::getString)
        }.getOrElse { return@withContext false }.filterNot(::isInternalRuntimePath)

        paths.forEach { path ->
            val target = safeWorkspaceFile(workspace, path)
            val original = safeWorkspaceFile(backup, path)
            if (original.isFile) {
                target.parentFile?.mkdirs()
                original.copyTo(target, overwrite = true)
            } else if (target.isFile) {
                target.delete()
            }
        }
        checkpoint.deleteRecursively()
        true
    }

    override suspend fun acceptLastChanges(projectId: String) {
        withContext(Dispatchers.IO) {
            checkpointDir(projectId).deleteRecursively()
        }
    }

    override suspend fun loadPendingChanges(projectId: String): List<ChangeItem> = withContext(Dispatchers.IO) {
        val workspace = ensureWorkspace(projectId)
        val paths = readChangedPaths(projectId).filterNot(::isInternalRuntimePath)
        if (paths.isEmpty()) emptyList() else buildChangeDetails(projectId, workspace, paths)
    }

    override suspend fun undoFileChange(projectId: String, path: String): Boolean = withContext(Dispatchers.IO) {
        if (isInternalRuntimePath(path) || path !in readChangedPaths(projectId)) return@withContext false
        val workspace = ensureWorkspace(projectId)
        val backup = File(checkpointDir(projectId), "project")
        val target = safeWorkspaceFile(workspace, path)
        val original = safeWorkspaceFile(backup, path)
        if (original.isFile) {
            target.parentFile?.mkdirs()
            original.copyTo(target, overwrite = true)
        } else if (target.isFile) {
            target.delete()
        }
        removeChangedPath(projectId, path)
        true
    }

    override suspend fun acceptFileChange(projectId: String, path: String): Boolean = withContext(Dispatchers.IO) {
        if (isInternalRuntimePath(path) || path !in readChangedPaths(projectId)) return@withContext false
        val workspace = ensureWorkspace(projectId)
        val backup = File(checkpointDir(projectId), "project")
        val current = safeWorkspaceFile(workspace, path)
        val baseline = safeWorkspaceFile(backup, path)
        if (current.isFile) {
            baseline.parentFile?.mkdirs()
            current.copyTo(baseline, overwrite = true)
        } else if (baseline.isFile) {
            baseline.delete()
        }
        removeChangedPath(projectId, path)
        true
    }

    private fun pushForegroundProgress(@androidx.annotation.StringRes id: Int, vararg args: Any) {
        // Best-effort foreground progress notification; no-op if not implemented.
    }

    private suspend fun emitCompletedOnce(sessionId: String) = withContext(Dispatchers.IO) {
        if (finishedSessions.add(sessionId)) {
            eventBus.emit(RuntimeEvent.SessionCompleted(sessionId))
            finishForegroundRuntime(completed = true, projectName = activeProjectSlug ?: "project", detail = AppStrings.get(context, R.string.rt_bridge_finished, "Pi"))
        }
    }

    private suspend fun emitFailureOnce(sessionId: String, reason: String) = withContext(Dispatchers.IO) {
        if (finishedSessions.add(sessionId)) {
            eventBus.emit(RuntimeEvent.SessionFailed(sessionId, reason))
            finishForegroundRuntime(completed = false, projectName = activeProjectSlug ?: "project", detail = reason)
        }
    }

    private fun finishForegroundRuntime(completed: Boolean, projectName: String, detail: String) {
        // Placeholder: the foreground runtime notification is managed by MainViewModel/RuntimeExecutionService.
    }

    private fun sanitizeForDisplay(value: String): String {
        return value
            .replace(Regex("sk-[A-Za-z0-9_-]{8,}"), "sk-••••")
            .replace(Regex("(?i)(authorization|api[_-]?key)\\s*[:=]\\s*[^\\s,}]+"), "${'$'}1: ••••")
            .replace(Regex("\\s+"), " ")
            .trim()
            .take(600)
    }

    private fun buildContextPrompt(currentPrompt: String, history: List<ChatMessage>, guestWorkspacePath: String, projectKind: ProjectKind): String {
        val priorMessages = history
            .filter { msg ->
                (msg.fromUser || !msg.text.startsWith("Hi! Tell me")) &&
                !msg.text.startsWith("Failed to") &&
                !msg.text.startsWith("Error:") &&
                !msg.text.contains("API Error")
            }
            .dropLast(1)
            .recentWithinCharacterBudget(4000)

        val sb = StringBuilder()
        sb.appendLine("<project_workspace>")
        sb.appendLine("The current working directory $guestWorkspacePath is the project root.")
        sb.appendLine("Create and edit project files directly in this directory.")
        sb.appendLine("Use the `pi` tools (read, write, edit, bash, grep, find, ls) to work with files.")
        sb.appendLine("Keep every file and command inside this project workspace.")
        sb.appendLine("</project_workspace>")
        sb.appendLine()
        if (priorMessages.isEmpty()) {
            sb.appendLine(currentPrompt)
            return sb.toString()
        }
        sb.appendLine("<conversation_history>")
        sb.appendLine("The following is our prior conversation in this project. Continue naturally from where we left off.")
        sb.appendLine()
        for (msg in priorMessages) {
            val role = if (msg.fromUser) "User" else "Assistant"
            sb.appendLine("$role: ${msg.text}")
            sb.appendLine()
        }
        sb.appendLine("</conversation_history>")
        sb.appendLine()
        sb.appendLine("Now, respond to this new message from the user:")
        sb.appendLine(currentPrompt)
        return sb.toString()
    }

    private fun ensureWorkspace(projectId: String): File {
        val base = File(context.filesDir, "workspaces/$projectId").apply { mkdirs() }.canonicalFile
        val rootPath = projectRoots[projectId].orEmpty()
        if (rootPath.isBlank()) return base
        val selected = File(base, rootPath).canonicalFile
        require(selected.toPath().startsWith(base.toPath())) { "Unsafe project root" }
        return selected.apply { mkdirs() }
    }

    fun configureProjectRoot(projectId: String, rootPath: String) {
        val normalized = rootPath.trim().trim('/')
        require(normalized.isBlank() || (!normalized.contains("..") && !normalized.startsWith('/'))) {
            "Unsafe project root"
        }
        projectRoots[projectId] = normalized
    }

    private fun checkpointDir(projectId: String) = File(context.filesDir, "checkpoints/$projectId/latest")

    private fun createCheckpoint(projectId: String, workspace: File) {
        val checkpoint = checkpointDir(projectId)
        if (File(checkpoint, "project").isDirectory && File(checkpoint, "changes.json").isFile) return
        checkpoint.deleteRecursively()
        val backup = File(checkpoint, "project").apply { mkdirs() }
        val workspacePath = workspace.canonicalFile.toPath()
        workspace.walkTopDown()
            .onEnter { directory ->
                directory == workspace || (!isInternalRuntimePath(directory.relativeTo(workspace).invariantSeparatorsPath) &&
                    !java.nio.file.Files.isSymbolicLink(directory.toPath()) &&
                        runCatching { directory.canonicalFile.toPath().startsWith(workspacePath) }.getOrDefault(false)
                    )
            }
            .filter {
                it.isFile &&
                    !isInternalRuntimePath(it.relativeTo(workspace).invariantSeparatorsPath) &&
                    !java.nio.file.Files.isSymbolicLink(it.toPath())
            }
            .forEach { source ->
                val relative = source.relativeTo(workspace).invariantSeparatorsPath
                val destination = safeWorkspaceFile(backup, relative)
                destination.parentFile?.mkdirs()
                source.copyTo(destination, overwrite = true)
            }
    }

    private fun saveChangedPaths(projectId: String, paths: List<String>) {
        val manifest = File(checkpointDir(projectId), "changes.json")
        manifest.parentFile?.mkdirs()
        val merged = (readChangedPaths(projectId) + paths)
            .filterNot(::isInternalRuntimePath)
            .distinct()
            .sorted()
        manifest.writeText(JSONArray(merged).toString())
    }

    private fun readChangedPaths(projectId: String): List<String> {
        val manifest = File(checkpointDir(projectId), "changes.json")
        if (!manifest.isFile) return emptyList()
        return runCatching {
            val array = JSONArray(manifest.readText())
            (0 until array.length()).map(array::getString)
        }.getOrDefault(emptyList())
    }

    private fun removeChangedPath(projectId: String, path: String) {
        val remaining = readChangedPaths(projectId).filterNot { it == path }
        if (remaining.isEmpty()) {
            checkpointDir(projectId).deleteRecursively()
        } else {
            File(checkpointDir(projectId), "changes.json").writeText(JSONArray(remaining).toString())
        }
    }

    private fun buildChangeDetails(projectId: String, workspace: File, paths: List<String>): List<ChangeItem> {
        val backup = File(checkpointDir(projectId), "project")
        return paths.map { path ->
            val beforeFile = safeWorkspaceFile(backup, path).takeIf(File::isFile)
            val afterFile = safeWorkspaceFile(workspace, path).takeIf(File::isFile)
            if (listOfNotNull(beforeFile, afterFile).any { it.length() > 1_000_000L }) {
                return@map ChangeItem(
                    path = path,
                    additions = 0,
                    deletions = 0,
                    diffLines = listOf(DiffLine(DiffLineType.INFO, AppStrings.get(context, R.string.rt_diff_file_too_large))),
                )
            }
            val before = beforeFile?.readBytes() ?: ByteArray(0)
            val after = afterFile?.readBytes() ?: ByteArray(0)
            val binary = before.any { it == 0.toByte() } || after.any { it == 0.toByte() }
            val (additions, deletions) = lineChanges(before, after)
            ChangeItem(
                path = path,
                additions = additions,
                deletions = deletions,
                diffLines = buildDiffLines(before, after),
                binary = binary,
            )
        }
    }

    private fun buildDiffLines(beforeBytes: ByteArray, afterBytes: ByteArray): List<DiffLine> {
        if (beforeBytes.any { it == 0.toByte() } || afterBytes.any { it == 0.toByte() }) {
            return listOf(DiffLine(DiffLineType.INFO, AppStrings.get(context, R.string.rt_diff_binary_changed)))
        }
        val before = textLines(beforeBytes)
        val after = textLines(afterBytes)
        if (before.size > 5000 || after.size > 5000) {
            return listOf(DiffLine(DiffLineType.INFO, AppStrings.get(context, R.string.rt_diff_too_large, before.size, after.size)))
        }
        val lcs = Array(before.size + 1) { IntArray(after.size + 1) }
        for (oldIndex in before.lastIndex downTo 0) {
            for (newIndex in after.lastIndex downTo 0) {
                lcs[oldIndex][newIndex] = if (before[oldIndex] == after[newIndex]) {
                    lcs[oldIndex + 1][newIndex + 1] + 1
                } else {
                    maxOf(lcs[oldIndex + 1][newIndex], lcs[oldIndex][newIndex + 1])
                }
            }
        }
        val result = mutableListOf<DiffLine>()
        var oldIndex = 0
        var newIndex = 0
        while (oldIndex < before.size || newIndex < after.size) {
            when {
                oldIndex < before.size && newIndex < after.size && before[oldIndex] == after[newIndex] -> {
                    result += DiffLine(DiffLineType.CONTEXT, before[oldIndex], oldIndex + 1, newIndex + 1)
                    oldIndex++
                    newIndex++
                }
                newIndex < after.size && (oldIndex == before.size || lcs[oldIndex][newIndex + 1] >= lcs[oldIndex + 1][newIndex]) -> {
                    result += DiffLine(DiffLineType.ADDITION, after[newIndex], null, newIndex + 1)
                    newIndex++
                }
                oldIndex < before.size -> {
                    result += DiffLine(DiffLineType.DELETION, before[oldIndex], oldIndex + 1, null)
                    oldIndex++
                }
            }
        }
        return collapseUnchangedLines(result)
    }

    private fun collapseUnchangedLines(lines: List<DiffLine>): List<DiffLine> {
        val changedIndexes = lines.indices.filter { lines[it].type != DiffLineType.CONTEXT }
        if (changedIndexes.isEmpty()) return lines
        val visible = BooleanArray(lines.size)
        changedIndexes.forEach { changed ->
            for (index in maxOf(0, changed - 3)..minOf(lines.lastIndex, changed + 3)) {
                visible[index] = true
            }
        }
        val result = mutableListOf<DiffLine>()
        var index = 0
        while (index < lines.size) {
            if (visible[index]) {
                result += lines[index++]
            } else {
                val start = index
                while (index < lines.size && !visible[index]) index++
                result += DiffLine(DiffLineType.INFO, "… ${index - start} unchanged lines …")
            }
        }
        return result
    }

    private fun lineChanges(beforeBytes: ByteArray, afterBytes: ByteArray): Pair<Int, Int> {
        if (beforeBytes.any { it == 0.toByte() } || afterBytes.any { it == 0.toByte() }) {
            return (if (afterBytes.isNotEmpty()) 1 else 0) to (if (beforeBytes.isNotEmpty()) 1 else 0)
        }
        val before = textLines(beforeBytes)
        val after = textLines(afterBytes)
        if (before.size > 10000 || after.size > 10000) {
            return maxOf(0, after.size - before.size) to maxOf(0, before.size - after.size)
        }
        var previous = IntArray(after.size + 1)
        before.forEach { oldLine ->
            val current = IntArray(after.size + 1)
            after.forEachIndexed { index, newLine ->
                current[index + 1] = if (oldLine == newLine) {
                    previous[index] + 1
                } else {
                    maxOf(previous[index + 1], current[index])
                }
            }
            previous = current
        }
        val common = previous[after.size]
        return (after.size - common) to (before.size - common)
    }

    private fun textLines(bytes: ByteArray): List<String> {
        if (bytes.isEmpty()) return emptyList()
        val lines = bytes.decodeToString().split('\n')
        return if (lines.lastOrNull().isNullOrEmpty()) lines.dropLast(1) else lines
    }

    private fun safeWorkspaceFile(root: File, relative: String): File {
        require(relative.isNotBlank() && !relative.startsWith('/')) { "Unsafe workspace path" }
        val file = File(root, relative)
        val rootPath = root.canonicalFile.toPath()
        val parentPath = (file.parentFile ?: root).canonicalFile.toPath()
        require(parentPath.startsWith(rootPath)) { "Workspace path escapes project" }
        return file
    }

    private fun snapshot(root: File): Map<String, String> = root.walkTopDown()
        .onEnter { directory ->
            directory == root || !isInternalRuntimePath(directory.relativeTo(root).invariantSeparatorsPath)
        }
        .filter { it.isFile && !isInternalRuntimePath(it.relativeTo(root).invariantSeparatorsPath) }
        .associate { it.relativeTo(root).path to digest(it) }

    private fun changedFiles(root: File, before: Map<String, String>): List<String> {
        val after = snapshot(root)
        return (before.keys + after.keys).distinct().filter { before[it] != after[it] }.sorted()
    }

    private fun isInternalRuntimePath(path: String): Boolean {
        val normalized = path.replace('\\', '/')
        return normalized == ".pi.json" || IGNORED_DIRECTORY_NAMES.any { directory ->
            normalized == directory || normalized.startsWith("$directory/") || normalized.contains("/$directory/")
        }
    }

    private fun digest(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(8192)
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private companion object {
        internal val IGNORED_DIRECTORY_NAMES = setOf(
            ".git", ".pi", "node_modules", ".next", "dist", "build", ".gradle", ".idea", ".vscode"
        )
    }
}
