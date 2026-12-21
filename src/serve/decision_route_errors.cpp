#include "serve/decision_route_errors.h"

#include "serve/request.h"

#include <utility>

namespace ninfer::serve {

void throw_decision_media_error(const DecisionMediaError& exception,
                                const std::vector<std::string>& params) {
    const bool budget = exception.kind() == DecisionMediaErrorKind::BudgetExceeded;
    throw ApiException({.status  = budget ? 413 : 400,
                        .type    = "invalid_request_error",
                        .message = exception.what(),
                        .param   = params.at(exception.image_index()),
                        .code    = budget ? "media_budget_exceeded" : "invalid_media"});
}

void throw_decision_input_error(const DecisionInputError& exception) {
    throw ApiException({.status  = 400,
                        .type    = "invalid_request_error",
                        .message = exception.what(),
                        .param   = dynamic_cast<const EmbeddingInstructionTooLong*>(&exception)
                                       ? "instruction"
                                       : "input",
                        .code    = "context_length_exceeded"});
}

void throw_decision_request_error(const RequestError& exception) {
    ApiError error;
    error.message        = exception.what();
    error.reason         = request_error_reason(exception);
    error.suspended_wait = exception.suspended_wait();
    switch (exception.kind()) {
    case RequestErrorKind::ContextLengthExceeded:
        error.param = "input";
        error.code  = "context_length_exceeded";
        break;
    case RequestErrorKind::MediaBudgetExceeded:
        error.status = 413;
        error.param  = "input";
        error.code   = "media_budget_exceeded";
        break;
    case RequestErrorKind::UnknownAdapter:
        error.status = 404;
        error.param  = "model";
        error.code   = "model_not_found";
        break;
    case RequestErrorKind::AdapterUnavailable:
        error.status = 409;
        error.param  = "model";
        error.code   = "adapter_unavailable";
        break;
    case RequestErrorKind::Overloaded:
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        break;
    case RequestErrorKind::QueueTimeout:
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case RequestErrorKind::Unavailable:
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    case RequestErrorKind::Cancelled:
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    case RequestErrorKind::IncompatibleOptions:
        error.code = "incompatible_options";
        break;
    }
    throw ApiException(std::move(error));
}

} // namespace ninfer::serve
