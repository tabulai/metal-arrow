#pragma once

namespace ma::detail {
// True in a process that has forked and not called exec since: a child forked
// after this library loaded, any of its descendants, or a fork child that
// loaded the library itself. macOS requires exec before a fork child uses
// system frameworks (fork(2) CAVEATS). Such a process never enters the
// Objective-C or Metal runtime and never runs work on libdispatch, whose
// queues are poisoned in the child of a process that had started workers.
// Cheap enough for every guard: two loads and getpid().
bool forked_child() noexcept;
} // namespace ma::detail
