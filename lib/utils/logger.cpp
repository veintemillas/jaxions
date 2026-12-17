#include<memory>
#include<cstdarg>
#include<cstdio>
#include<cstring>
#include"utils/logger.h"

namespace AxionsLog {
	std::shared_ptr<Logger> myLog;
	const char	levelTable[3][16] = { " Msg ", "Debug", "Error" };

	void logNotice(const char *file, const int line, const char *format, ...)
	{
		if (commRank() != 0)
			return;

		char message[MSG_SIZE];
		va_list args;
		va_start(args, format);
		std::vsnprintf(message, sizeof(message), format, args);
		va_end(args);

		/* Logger::printMsg supplies its own newline.  Normalize the terminal
		 * output too, so callers may use either old-style formats ending in '\n'
		 * or plain message formats without producing blank log lines. */
		size_t length = std::strlen(message);
		while (length > 0 && (message[length-1] == '\n' || message[length-1] == '\r'))
			message[--length] = '\0';

		std::printf("%s\n", message);
		std::fflush(stdout);
		if (myLog != nullptr)
		{
			(*myLog)(LOG_MSG, file, line, "%s", message);
			myLog->flushLog();
		}
	}
}

void	createLogger(const int index, const LogMpi logMpi, const VerbosityLevel verbosity) {
	static bool	initLog = false;

	if	(initLog == false) {
		AxionsLog::myLog = std::make_shared<AxionsLog::Logger>(index, logMpi, verbosity);
	}	else	{
		LogMsg(VERB_HIGH, "Logger already initialized");
	}
}

